using System.Data;
using System.Data.Common;
using System.Globalization;
using System.Text;

using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Storage;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace AI.Faces;

/// <summary>
/// Nearest-neighbour search over face snapshots (the anchors in <c>ext_ai_faces_identity_anchor</c>).
///
/// Snapshots are the search set for both identity matching during analysis and local performer suggestions.
/// Each face holds a bounded, coverage-chosen set (see <see cref="AiFaceAnchorSelector"/>), so a face seen in
/// a thousand tracks costs as much to search as one seen in twenty, and a face whose per-file vectors were
/// lost still has its snapshots. Cove's own per-track face vectors stay as they are: splitting a face,
/// marking it not present in a file, undoing a merge and the per-appearance review all need the vector of
/// each file's track.
///
/// On PostgreSQL the search uses an HNSW index (m=32, ef_construction=200) built in the background by
/// <see cref="EnsureIndexAsync"/>, queried with ef_search=100 and a relaxed iterative scan so a filter that
/// drops rows (the query face's own snapshots) still returns k rows. Measured on a real library's 103k
/// snapshots: 4.3 ms a query, 97.4% of the exact top 40 and every neighbour at cosine 0.35 or above, against
/// about 0.25 s for an exact scan of Cove's per-track vectors. Without the index (while it builds, or a
/// snapshot of another dimension) the same query is answered exactly by a scan.
/// </summary>
internal static class AiFaceAnchorSearch
{
    /// <summary>ArcFace embeddings; the index is built for this width.</summary>
    internal const int IndexedDimensions = 512;

    internal const int EfSearch = 100;

    internal static string IndexName(int dimensions) => $"ix_ext_ai_faces_identity_anchor_hnsw_d{dimensions}";

    internal sealed record AnchorMatch(int IdentityId, float Similarity);

    /// <summary>The <paramref name="k"/> snapshots nearest to <paramref name="query"/>, skipping one identity's own.</summary>
    public static async Task<IReadOnlyList<AnchorMatch>> NearestAsync(
        DbContext db,
        IReadOnlyList<float> query,
        int k,
        int? excludeIdentityId,
        CancellationToken ct)
    {
        if (query.Count == 0 || k <= 0)
        {
            return [];
        }

        if (!IsPostgres(db))
        {
            return await NearestInMemoryAsync(db, query, k, excludeIdentityId, ct);
        }

        // The dimension is an integer we format ourselves; the vector travels as a text parameter and is cast
        // in SQL, so the ORDER BY expression is the one the index was built on.
        var dimensions = query.Count.ToString(CultureInfo.InvariantCulture);
        var sql = $"""
            SELECT a.identity_id, 1 - (a.vector::vector({dimensions}) <=> @query::vector({dimensions})) AS similarity
            FROM ext_ai_faces_identity_anchor a
            WHERE vector_dims(a.vector) = {dimensions} AND a.identity_id <> @exclude
            ORDER BY a.vector::vector({dimensions}) <=> @query::vector({dimensions})
            LIMIT @k
            """;

        var connection = db.Database.GetDbConnection();
        var openedHere = connection.State != ConnectionState.Open;
        if (openedHere)
        {
            await db.Database.OpenConnectionAsync(ct);
        }

        try
        {
            // SET LOCAL needs a transaction; reuse the caller's when there is one so its view stays consistent.
            var ownTransaction = db.Database.CurrentTransaction is null
                ? await connection.BeginTransactionAsync(ct)
                : null;
            var transaction = ownTransaction ?? db.Database.CurrentTransaction!.GetDbTransaction();
            try
            {
                await using (var settings = connection.CreateCommand())
                {
                    settings.Transaction = transaction;
                    settings.CommandText = $"SET LOCAL hnsw.ef_search = {EfSearch}; SET LOCAL hnsw.iterative_scan = relaxed_order;";
                    await settings.ExecuteNonQueryAsync(ct);
                }

                var matches = new List<AnchorMatch>(k);
                await using (var command = connection.CreateCommand())
                {
                    command.Transaction = transaction;
                    command.CommandText = sql;
                    AddParameter(command, "query", FormatVector(query));
                    // Identity ids are positive, so 0 excludes nothing and keeps the parameter typed.
                    AddParameter(command, "exclude", excludeIdentityId ?? 0);
                    AddParameter(command, "k", k);
                    await using var reader = await command.ExecuteReaderAsync(ct);
                    while (await reader.ReadAsync(ct))
                    {
                        matches.Add(new AnchorMatch(reader.GetInt32(0), (float)reader.GetDouble(1)));
                    }
                }

                // A relaxed iterative scan may return rows slightly out of order.
                matches.Sort(static (left, right) => right.Similarity.CompareTo(left.Similarity));
                return matches;
            }
            finally
            {
                if (ownTransaction is not null)
                {
                    await ownTransaction.RollbackAsync(CancellationToken.None);
                    await ownTransaction.DisposeAsync();
                }
            }
        }
        finally
        {
            if (openedHere)
            {
                await db.Database.CloseConnectionAsync();
            }
        }
    }

    /// <summary>
    /// Builds the snapshot index if it is missing, without blocking writers (CONCURRENTLY) and without parallel
    /// workers: a parallel HNSW build shares its graph through shared memory, which failed on Windows with
    /// "could not create shared memory segment" at this size. A single-threaded build of 103k snapshots took
    /// about 4.5 minutes. An index left invalid by an interrupted build is dropped and rebuilt.
    /// </summary>
    public static async Task EnsureIndexAsync(IServiceScopeFactory scopeFactory, ILogger? logger, CancellationToken ct)
    {
        await using var scope = scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<DbContext>();
        if (!IsPostgres(db))
        {
            return;
        }

        var name = IndexName(IndexedDimensions);
        var connection = db.Database.GetDbConnection();
        await db.Database.OpenConnectionAsync(ct);
        try
        {
            var valid = await ScalarAsync(connection, $"""
                SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
                WHERE c.relname = '{name}'
                """, ct);
            if (valid is true)
            {
                return;
            }

            if (valid is false)
            {
                logger?.LogInformation("Dropping the face snapshot index left invalid by an interrupted build");
                await ExecuteAsync(connection, $"DROP INDEX CONCURRENTLY IF EXISTS {name};", ct);
            }

            logger?.LogInformation("Building the face snapshot index {Index} in the background", name);
            var started = System.Diagnostics.Stopwatch.StartNew();
            await ExecuteAsync(connection, "SET max_parallel_maintenance_workers = 0; SET maintenance_work_mem = '512MB';", ct);
            try
            {
                await ExecuteAsync(connection, $"""
                    CREATE INDEX CONCURRENTLY IF NOT EXISTS {name}
                    ON ext_ai_faces_identity_anchor
                    USING hnsw ((vector::vector({IndexedDimensions})) vector_cosine_ops)
                    WITH (m = 32, ef_construction = 200)
                    WHERE vector_dims(vector) = {IndexedDimensions};
                    """, ct, timeoutSeconds: 0);
            }
            finally
            {
                await ExecuteAsync(connection, "RESET max_parallel_maintenance_workers; RESET maintenance_work_mem;", CancellationToken.None);
            }

            logger?.LogInformation("Built the face snapshot index {Index} in {Seconds:F0}s", name, started.Elapsed.TotalSeconds);
        }
        finally
        {
            await db.Database.CloseConnectionAsync();
        }
    }

    // Test databases (EF in-memory) have no pgvector; rank every snapshot exactly instead.
    private static async Task<IReadOnlyList<AnchorMatch>> NearestInMemoryAsync(
        DbContext db,
        IReadOnlyList<float> query,
        int k,
        int? excludeIdentityId,
        CancellationToken ct)
    {
        var anchors = await db.Set<ExtAiFacesIdentityAnchorEntity>().AsNoTracking()
            .Where(anchor => excludeIdentityId == null || anchor.IdentityId != excludeIdentityId)
            .Select(anchor => new { anchor.IdentityId, anchor.Vector })
            .ToListAsync(ct);
        return anchors
            .Select(anchor => (anchor.IdentityId, Vector: anchor.Vector.ToArray()))
            .Where(anchor => anchor.Vector.Length == query.Count)
            .Select(anchor => new AnchorMatch(anchor.IdentityId, (float)Cosine(query, anchor.Vector)))
            .OrderByDescending(static match => match.Similarity)
            .Take(k)
            .ToArray();
    }

    private static bool IsPostgres(DbContext db)
        => db.Database.ProviderName?.Contains("Npgsql", StringComparison.Ordinal) == true;

    private static string FormatVector(IReadOnlyList<float> vector)
    {
        var text = new StringBuilder(vector.Count * 12).Append('[');
        for (var index = 0; index < vector.Count; index++)
        {
            if (index > 0)
            {
                text.Append(',');
            }

            text.Append(vector[index].ToString("R", CultureInfo.InvariantCulture));
        }

        return text.Append(']').ToString();
    }

    private static void AddParameter(DbCommand command, string name, object value)
    {
        var parameter = command.CreateParameter();
        parameter.ParameterName = name;
        parameter.Value = value;
        command.Parameters.Add(parameter);
    }

    private static async Task<object?> ScalarAsync(DbConnection connection, string sql, CancellationToken ct)
    {
        await using var command = connection.CreateCommand();
        command.CommandText = sql;
        var value = await command.ExecuteScalarAsync(ct);
        return value is DBNull ? null : value;
    }

    private static async Task ExecuteAsync(DbConnection connection, string sql, CancellationToken ct, int? timeoutSeconds = null)
    {
        await using var command = connection.CreateCommand();
        command.CommandText = sql;
        if (timeoutSeconds is { } timeout)
        {
            command.CommandTimeout = timeout;
        }

        await command.ExecuteNonQueryAsync(ct);
    }

    private static double Cosine(IReadOnlyList<float> left, float[] right)
    {
        double dot = 0, leftNorm = 0, rightNorm = 0;
        for (var index = 0; index < right.Length; index++)
        {
            dot += left[index] * right[index];
            leftNorm += left[index] * left[index];
            rightNorm += right[index] * right[index];
        }

        return leftNorm <= 0 || rightNorm <= 0 ? 0 : dot / Math.Sqrt(leftNorm * rightNorm);
    }
}
