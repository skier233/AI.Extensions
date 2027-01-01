using System.Text.Json;
using Cove.Core.Entities;
using Cove.Data;
using Microsoft.EntityFrameworkCore;
using AI.Faces;
using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceReviewEvidenceTests
{
    private static ReviewSample Sample(string asset, float x, float y = 0)
        => new(asset, [x, y, MathF.Sqrt(Math.Max(0, 1 - x * x - y * y))]);

    private static Cove.Core.Interfaces.FaceReviewSupport? CompareSamples(
        ReviewSample[] observations, ReviewSample[] target, ReviewSample[] competitors, bool limitedOnly = false)
    {
        var match = AiFaceReviewScoring.Screen(observations, target, false, default, limitedOnly);
        return match != null && competitors.All(match.Consider) ? match.Result : null;
    }

    [Fact]
    public void EveryObservationNeedsThreeDistinctOtherAssetsAndAClearLead()
    {
        ReviewSample[] target = [Sample("a", .67f), Sample("b", .58f), Sample("c", .51f)];
        ReviewSample[] rivals = [Sample("other", .33f)];
        var candidate = Sample("own", 1);
        var support = CompareSamples([candidate], target, rivals);
        Assert.NotNull(support);
        Assert.Equal(3, support.SupportingAssets);
        Assert.Equal(.67f, support.Similarity, 3);
        Assert.Equal(.33f, support.CompetingSimilarity, 3);
        Assert.Null(CompareSamples([candidate], [target[0], target[0], target[2]], rivals));
        Assert.Null(CompareSamples([candidate], [target[0], target[1], Sample("own", 1)], rivals));
        Assert.Null(CompareSamples([candidate], target, [Sample("other", .56f)]));
        Assert.Null(CompareSamples([candidate], target, []));
        Assert.Null(CompareSamples([candidate, Sample("second", 0, 1)], target, rivals));
        Assert.Null(CompareSamples([candidate], [Sample("a", .56f), target[1], target[2]], [Sample("other", .47f)]));
    }

    [Fact]
    public void LimitedEvidenceKeepsTheRivalAndEveryObservationChecksAndExcludesStrongMatches()
    {
        ReviewSample[] rivals = [Sample("other", .33f)];
        ReviewSample[] candidate = [Sample("own", 1)];
        ReviewSample[] target = [Sample("a", .54f), Sample("b", .53f), Sample("c", .51f)];
        Assert.Null(CompareSamples(candidate, target, rivals));
        Assert.NotNull(CompareSamples(candidate, target, rivals, limitedOnly: true));
        target[0] = Sample("a", .67f);
        Assert.Null(CompareSamples(candidate, target, rivals, limitedOnly: true));
        Assert.Equal(1, CompareSamples(candidate, [target[0]], rivals, limitedOnly: true)?.SupportingAssets);
        Assert.Null(CompareSamples(candidate, [Sample("own", 1)], rivals, limitedOnly: true));
        Assert.Null(CompareSamples(candidate, [Sample("a", .49f)], rivals, limitedOnly: true));
        Assert.Null(CompareSamples(candidate, [target[2]], [Sample("other", .4f)], limitedOnly: true));
        Assert.Null(CompareSamples(candidate, [target[0]], [Sample("other", .49f)], limitedOnly: true));
        Assert.Null(CompareSamples([.. candidate, Sample("second", 0, 1)], target, rivals, limitedOnly: true));
    }

    [Fact]
    public async Task Compare_RequiresAcceptedEvidenceAndProtectsSharedMediaAndCorrections()
    {
        await using var db = new CoveContext(new DbContextOptionsBuilder<CoveContext>()
            .UseInMemoryDatabase(Guid.NewGuid().ToString()).Options);
        var target = new Performer { Name = "Target" };
        var other = new Performer { Name = "Other" };
        var confirmed = new Face { Performer = target, PrimarySourceKey = "anchor" };
        var competitor = new Face { Performer = other, PrimarySourceKey = "rival" };
        db.AddRange(target, other, confirmed, competitor);
        await db.SaveChangesAsync();
        var candidate = new Face { PrimarySourceKey = "candidate", TopSuggestionLocalPerformerId = target.Id, TopSuggestionPerformerId = target.Id };
        db.Add(candidate);
        await db.SaveChangesAsync();
        int hostId = 20;
        void AddVector(Face face, string asset, int axis)
        {
            var vector = new float[512];
            vector[axis] = 1;
            db.Add(new FaceAppearance
            {
                FaceId = face.Id, HostId = face == candidate ? 12 : hostId++, HostType = FaceAppearanceHostType.Image,
                SourceKey = "ext:ai.faces", Payload = JsonSerializer.SerializeToDocument(new { assetId = asset, trackKey = "track" }),
            });
            db.Add(new Embedding
            {
                HostType = EmbeddingHostType.Face, HostId = face.Id, Modality = EmbeddingModality.Face,
                Kind = "face.embed.v1", KindFamily = "face.v1", SourceKey = "ext:ai.faces", Dim = 512,
                Vector = new Pgvector.Vector(vector), Meta = JsonSerializer.SerializeToDocument(new { assetId = asset, norm = "20", trackKey = "track", hostRefKey = face.PrimarySourceKey }),
            });
        }
        foreach (var asset in new[] { "a", "b", "c" })
            AddVector(confirmed, asset, 0);
        AddVector(competitor, "other", 1);
        AddVector(candidate, "new", 0);
        await db.SaveChangesAsync();

        async Task<Dictionary<int, Cove.Core.Interfaces.FaceReviewSupport>> Compare(
            string? doubtful = null, AiFaceIdentityExclusions? exclusions = null, bool? limitedOnly = false)
            => await AiFaceReviewEvidenceProvider.CompareAsync(db, target.Id, 1, [candidate.Id], 16,
                doubtful is null ? new HashSet<string>() : new HashSet<string> { doubtful },
                exclusions ?? AiFaceIdentityExclusions.Empty, default, limitedOnly);

        Assert.Empty(await Compare());
        db.Add(new FaceSuggestionDecision { FaceId = confirmed.Id, PerformerId = target.Id, UserId = 1, Decision = "accept" });
        await db.SaveChangesAsync();
        Assert.False((await Compare())[candidate.Id].SharesMedia);
        // Both groups at once (what the host asks for) mark the same match strong.
        Assert.True((await Compare(limitedOnly: null))[candidate.Id].Strong);
        Assert.Empty(await AiFaceReviewEvidenceProvider.CompareAsync(db, target.Id, 2, [candidate.Id], 16,
            new HashSet<string>(), AiFaceIdentityExclusions.Empty, default));
        // Track keys can repeat when a path is reused. One vector cannot cover both appearances.
        var secondRun = new FaceAppearance
        {
            FaceId = candidate.Id, HostId = 99, HostType = FaceAppearanceHostType.Image, SourceKey = "ext:ai.faces",
            SourceRunId = "other-run", Payload = JsonSerializer.SerializeToDocument(new { assetId = "new", trackKey = "track" }),
        };
        db.Add(secondRun);
        await db.SaveChangesAsync();
        Assert.Empty(await Compare());
        secondRun.SourceRunId = null;
        await db.SaveChangesAsync();
        Assert.Empty(await Compare());
        db.Remove(secondRun);
        await db.SaveChangesAsync();
        var moved = await db.Embeddings.FirstAsync(e => e.HostId == confirmed.Id);
        var original = moved.Meta;
        moved.Meta = JsonSerializer.SerializeToDocument(new
        {
            assetId = original!.RootElement.GetProperty("assetId").GetString(), norm = "20", trackKey = "track", hostRefKey = "unconfirmed",
        });
        await db.SaveChangesAsync();
        Assert.Empty(await Compare());
        Assert.Equal(2, (await Compare(limitedOnly: true))[candidate.Id].SupportingAssets);
        var both = (await Compare(limitedOnly: null))[candidate.Id];
        Assert.False(both.Strong);
        Assert.Equal(2, both.SupportingAssets);
        moved.Meta = original;
        var uncovered = new FaceAppearance { FaceId = candidate.Id, HostId = 8, HostType = FaceAppearanceHostType.Image, SourceKey = "ext:ai.faces" };
        db.Add(uncovered);
        await db.SaveChangesAsync();
        Assert.Empty(await Compare());
        db.Remove(uncovered);
        await db.SaveChangesAsync();
        Assert.Empty(await Compare("anchor"));
        Assert.Empty(await Compare(exclusions: AiFaceIdentityExclusions.FromPairs([new("candidate", "anchor")])));
        db.Add(new FaceAppearance { FaceId = confirmed.Id, HostId = 12, HostType = FaceAppearanceHostType.Image, SourceKey = "ext:ai.faces" });
        await db.SaveChangesAsync();
        Assert.True((await Compare())[candidate.Id].SharesMedia);
        // A close rival beyond the first page must still veto a match.
        // Rival reads use only the vector, so the filler needs no appearances or metadata.
        var distant = new float[512];
        distant[1] = 1;
        var filler = new Pgvector.Vector(distant);
        db.AddRange(Enumerable.Range(0, AiFaceReviewEvidenceProvider.RivalPageSize).Select(_ => new Embedding
        {
            HostType = EmbeddingHostType.Face, HostId = competitor.Id, Modality = EmbeddingModality.Face,
            Kind = "face.embed.v1", KindFamily = "face.v1", SourceKey = "ext:ai.faces", Dim = 512, Vector = filler,
        }));
        AddVector(competitor, "late-rival", 0);
        await db.SaveChangesAsync();
        Assert.Empty(await Compare());
        db.Remove(await db.Embeddings.OrderBy(e => e.Id).LastAsync());
        await db.SaveChangesAsync();
        Assert.True((await Compare())[candidate.Id].SharesMedia);
        db.Add(new FaceSuggestionDecision { FaceId = candidate.Id, PerformerId = target.Id, UserId = 1, Decision = "reject" });
        await db.SaveChangesAsync();
        Assert.Empty(await Compare());
        Assert.Null(candidate.PerformerId);
    }
}
