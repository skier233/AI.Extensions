using Cove.Core.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

/// <summary>
/// Reads which Cove performer the faces behind a set of identities are linked to, for passes that must keep
/// differently linked identities apart.
/// </summary>
internal static class AiFaceLinkedPerformerLoader
{
    public static Func<IReadOnlyCollection<string>, CancellationToken, Task<AiFaceLinkedPerformers>> Create(IServiceScopeFactory scopeFactory)
        => async (faceKeys, ct) =>
        {
            if (faceKeys.Count == 0)
            {
                return AiFaceLinkedPerformers.FromLinks([]);
            }

            await using var scope = scopeFactory.CreateAsyncScope();
            var keys = faceKeys.Distinct(StringComparer.Ordinal).ToArray();
            // Every user's links count, whoever started the run: a link says who the face is.
            var links = await scope.ServiceProvider.GetRequiredService<DbContext>().Set<Face>()
                .AsNoTracking()
                .IgnoreQueryFilters()
                .Where(face => (face.PerformerId != null || face.MergedIntoFaceId != null) && face.PrimarySourceKey != null && keys.Contains(face.PrimarySourceKey))
                .Select(static face => new { FaceKey = face.PrimarySourceKey!, face.PerformerId, face.MergedIntoFaceId })
                .ToListAsync(ct);
            var result = AiFaceLinkedPerformers.FromLinks(links.Where(link => link.MergedIntoFaceId == null)
                .Select(link => new KeyValuePair<string, int>(link.FaceKey, link.PerformerId!.Value)));
            result.MergedFaceKeys.UnionWith(links.Where(link => link.MergedIntoFaceId != null).Select(link => link.FaceKey));
            return result;
        };
}
