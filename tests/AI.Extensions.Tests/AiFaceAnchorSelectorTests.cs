using AI.Faces;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceAnchorSelectorTests
{
    [Fact]
    public void SelectForCoverage_KeepsADifferentLookOverSharperNearDuplicates()
    {
        // Twelve sharp shots of one look and one softer shot of another: ranking by quality would drop the
        // only anchor that recognises the second look.
        var sameLook = Enumerable.Range(0, 12).Select(index => Anchor([1f, 0.01f * index, 0f], quality: 30 - index)).ToList();
        var otherLook = Anchor([0f, 0f, 1f], quality: 5);

        var selected = AiFaceAnchorSelector.SelectForCoverage([.. sameLook, otherLook], coverageSimilarity: 0.5);

        Assert.Equal(12, selected.Count);
        Assert.Contains(otherLook, selected);
        // The near-duplicate that goes is the one with the lowest quality.
        Assert.DoesNotContain(sameLook[^1], selected);
    }

    [Fact]
    public void SelectForCoverage_PrefersTheCandidateThatResemblesTheMostTargets()
    {
        // Targets: three tracks of look A, one of look B. Candidates: one for A, one for B, then two more
        // near look B. With room for two, coverage keeps one for each look.
        IReadOnlyList<float>[] targets = [[1f, 0f], [0.98f, 0.2f], [0.97f, -0.24f], [0f, 1f]];
        var forA = Anchor([1f, 0.05f], quality: 1);
        var forB = Anchor([0.05f, 1f], quality: 40);
        var alsoB = Anchor([0.1f, 1f], quality: 39);

        var selected = AiFaceAnchorSelector.SelectForCoverage([forB, alsoB, forA], targets, coverageSimilarity: 0.5, maxAnchors: 2);

        Assert.Equal([forA, forB], selected);
    }

    [Fact]
    public void SelectForCoverage_KeepsEveryCandidateWhenThereIsRoom()
    {
        var candidates = Enumerable.Range(0, 5).Select(index => Anchor([1f, index], quality: index)).ToList();

        Assert.Equal(candidates, AiFaceAnchorSelector.SelectForCoverage(candidates, coverageSimilarity: 0.5));
    }

    [Fact]
    public void SelectForCoverage_FillsLeftoverSlotsByQuality()
    {
        // One candidate already resembles every target, so the other slot goes to the sharper of the rest.
        IReadOnlyList<float>[] targets = [[1f, 0f]];
        var covering = Anchor([1f, 0f], quality: 1);
        var sharp = Anchor([0f, 1f], quality: 50);
        var soft = Anchor([0f, -1f], quality: 2);

        var selected = AiFaceAnchorSelector.SelectForCoverage([soft, sharp, covering], targets, coverageSimilarity: 0.5, maxAnchors: 2);

        Assert.Equal([covering, sharp], selected);
    }

    private static StoredFaceAnchor Anchor(float[] vector, double quality)
        => new() { ModelKey = "m", QualityScore = quality, Vector = [.. vector] };
}
