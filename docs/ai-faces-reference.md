# AI.Faces technical reference

AI.Faces detects faces, stores evidence and supplies suggestions to Cove. It can combine duplicate faces that belong to one performer. A suggestion or an evidence score alone cannot assign a performer in **Review Faces**.

For the review lists, access rules, save checks and manual undo procedure, see [Face review in Cove](https://github.com/yourcove/cove/blob/main/docs/contributing/face-review.md). In a local Cove checkout, the file is `docs/contributing/face-review.md`.

| Question | Section |
| --- | --- |
| How does a detection become a face? | [Normal analysis](#1-normal-analysis) |
| What does the confidence score mean? | [Suggestions](#2-suggestions) |
| Why does a candidate fail the evidence check? | [Evidence for Review Faces](#3-evidence-for-review-faces) |
| How are a performer's faces combined? | [Combining a performer's faces](#4-combining-a-performers-faces) |
| Which task can correct a problem? | [Maintenance and correction](#5-maintenance-and-correction) |
| How can I restore a missing track vector? | [Repair missing face evidence](#6-repair-missing-face-evidence) |

## Operating principles

1. Keep different people separate. Preserve corrections when the evidence changes.
2. Identify the same person across different appearances.
3. Decrease manual work where the evidence permits it.

There is no required number of faces per performer. Several faces can represent different appearances of one person. Do not decrease a threshold only to reduce the number of faces.

## Terms and values

| Term | Definition |
| --- | --- |
| Asset | An input to the AI server. The asset ID usually identifies a file. |
| Host | The video or image record in Cove. The host can have more than one file. |
| Run | One recorded analysis of a host. Different runs can use the same path and track key. |
| Detection | A face location in an image or in one video frame. |
| Track | A group of detections that the analysis assigns to one face in an asset. |
| Observation | A vector that represents a track for comparison. |
| Identity | An extension record for a person or one appearance of that person. A provisional identity can exist before a visible Cove face. |
| Snapshot | A vector that the extension keeps for future identity comparisons. The code also calls this vector an anchor. |
| Norm | The length of the original embedding vector. Cove stores a unit vector and keeps the original norm in the metadata. |
| Similarity | The cosine of the angle between two vectors. A higher value indicates a closer match. |
| Margin | The minimum difference between the best score and a competing score. |

For adjustable limits, the tables give the defaults in [AiFacesSettings.cs](../extensions/AI.Faces/AiFacesSettings.cs). An installation can have different values. Some limits are fixed in the code. A setting name identifies an adjustable value. The interface does not show all settings. All times are in seconds unless the text specifies another unit.

## 1. Normal analysis

AI Core sends the media paths to the configured AI server. AI.Faces uses the detections and embeddings to prepare tracks. It compares the tracks with stored identities. It can create a new identity, update an existing identity or leave a track without an identity.

During replacement, the [persistence service](../extensions/AI.Faces/AiFacesPersistenceService.cs) identifies the affected runs from the host records. It preserves old vectors without a run ID. A path alone cannot identify a run. A new analysis of one file must preserve vectors from other hosts for the same face. A normal analysis can change tracks, identity assignments and observation counts. For a missing vector on an existing track, use [evidence repair](#6-repair-missing-face-evidence).

### Track construction

The [preparation service](../extensions/AI.Faces/AiFacePreparationService.cs) starts one track per image detection. For video, the frame gap is the difference between sample positions. It is not a time interval.

| Fixed condition | Result |
| --- | --- |
| Gap of 1 to 3 frames | Permit continuation if the box overlap is at least 0.50 or the embedding similarity is at least 0.68. |
| Gap of 4 to 12 frames for an open track | Require an embedding similarity of at least 0.82. The tracker normally closes an unmatched track after the comparison at gap 4. |
| Gap above 12 frames | Do not continue that track. |
| Detection score below 0.30 or norm below 10 | Exclude the observation from the minimum quality set. |
| Detection score at least 0.65 and norm at least 18 | Permit the observation to identify a face. A track needs at least one such observation. |
| Box area at least 0.01 in normalized coordinates or 4,096 square pixels | An observation that also passes the identity checks can supply a snapshot. |
| Similarity of at least 0.96 to a selected representative | Omit the duplicate. Keep a maximum of six representative embeddings per track. |

A new identity requires a sample that passes the area and identity checks or a valid reference match. A smaller sample can match an existing identity if it passes the identity checks.

Box overlap is the intersection area divided by the union area. The continuation score must be positive. Its formula is `0.35 × overlap + 0.65 × similarity − min(0.25, 0.025 × (gap − 1))`.

### Assignment to an identity

| Operation | Default minimum | Default margin | Settings |
| --- | ---: | ---: | --- |
| Combine tracks within one asset | 0.48 | 0.02 | `AssetClusterSimilarityThreshold`, `AssetClusterAmbiguityMargin` |
| Match an existing identity | 0.50 | 0.05 | `IdentityMatchThreshold`, `IdentityAmbiguityMargin` |
| Match a reference identity during preparation | 0.58 | 0.03 | `ReferenceMatchThreshold`, `ReferenceAmbiguityMargin` |

The [asset clusterer](../extensions/AI.Faces/AiAssetFaceClusterer.cs) keeps tracks separate if they share a frame. The [co-occurrence check](../extensions/AI.Faces/AiAssetFaceCoOccurrence.cs) also protects identity assignment and reconciliation during analysis.

One shared frame is sufficient for an asset with one sampled frame. For an asset with several sampled frames, the check requires at least two shared frames. A reference match cannot override that exclusion.

For initial assignment, the extension uses the first active reference pack in pack ID order. A conflict with the reference on a matched identity prevents that assignment.

The identity search requests up to 20 candidates per query vector. For each input vector, the extension finds its best similarity to a stored snapshot. The identity score is the mean of the two highest results, or the only result.

If the identity already includes the asset, the extension can decrease the minimum by 0.07 to 0.43. Overlapping frame ranges prevent this decrease. The minimum cannot go below zero.

A lead below the identity margin usually prevents assignment. An exception applies if every close competitor appears to duplicate the best identity. Each pair must have compatible references, no exclusion and a score at least equal to `ConsolidationSimilarityThreshold`.

During an update, the extension discards a new snapshot if its similarity to a stored snapshot is at least 0.975. It keeps up to 12 snapshots and the 32 most recent distinct asset IDs for each identity. These limits do not remove the other appearances from Cove.

### Promotion and video presence

Promotion makes an identity eligible for a visible face. A reference match, an image or evidence from more than one asset can cause promotion. A single video can also supply sufficient evidence.

| Setting | Default | Function |
| --- | ---: | --- |
| `PromotionMinimumVideoSamples` | 24 | A track with this many samples meets the video requirement. |
| `SparseVideoPromotionFrameIntervalSeconds` | 10 | At this interval or longer, the sparse video rules can also permit promotion. |
| `PromotionMinimumSparseVideoSamples` | 2 | Minimum sample count for the sparse rule |
| `PromotionMinimumSparseVideoSampleCoverageRatio` | 0.10 | Required fraction of estimated sample positions |
| `PromotionMinimumVideoEvidenceSeconds` | 24 | Minimum time that the sparse samples represent |
| `MinimumVideoFacePresenceSeconds` | 8 | Minimum screen time for the video presence check. Zero disables this check. |

For a known duration, divide the duration by the sample interval and round up. Multiply that count by the coverage ratio and round up again. With default settings, limit this result to a minimum of 2 and a maximum of 24. Without a known duration, use the minimum sample count.

The sparse rule requires both the sample count and the represented time. Use the larger of the sample count times the interval and the track span plus one interval. Limit the result to the known duration. One sample is sufficient if the known positive duration does not exceed one sparse interval.

The video presence check is separate from promotion. The extension limits the minimum screen time to half the video duration. If the duration is unknown, it uses the available sample span. Images have no screen time requirement.

The default keyframe settings are 0.86 for `DetectionKeyframeIoUThreshold`, 2.5 seconds for `DetectionKeyframeMaxGapSeconds` and 18 for `MaxDetectionKeyframesPerTrack`. These settings control the stored locations for a track.

## 2. Suggestions

The [suggester](../extensions/AI.Faces/AiFaceSuggester.cs) uses up to four of the most recent embeddings of the source face. For each vector, it requests up to 40 neighbors from the same source, modality, kind family and semantic class. It excludes the source face before the search limit.

When Cove requests reference matches, the extension searches up to 12 neighbors per source vector in each compatible active reference pack. The extension limits the requested number of suggestions to the range 1 to 10.

### Confidence calculations

The confidence scale is 0 to 100. A score of 80 does not mean an 80 percent probability of a correct identity. The review comparison uses separate similarity checks.

For local results, keep the best score per neighboring face for each performer. Let `B` be the highest score and `M` the mean of up to three highest scores. Let `F` be the number of distinct matched faces and `N` the number of matched observations.

```text
Local confidence = 100 × (0.50 B + 0.35 M + 0.10 min(F / 3, 1) + 0.05 min(N / 6, 1))
```

For a reference suggestion, use the ordered reference matches for that identity. Use the highest score for `B`, the mean of up to three highest scores for `M` and the match count for `N`.

```text
Reference confidence = 100 × (0.65 B + 0.30 M + 0.05 min(N / 4, 1))
```

The extension rounds the base scores to one decimal place. Each additional supporting pack adds 8 points, up to 12 additional points. If at least two different reference identities reach 55 points, the extension marks a conflict. It multiplies each qualifying score by 0.85. A reference conflict can occur even when the saved first choice identifies the target performer.

### Performer tags on media

If another linked face already accounts for a performer tag on that host, the tag gives no support to this candidate. This check uses stored appearances. It prevents the link of one person from supplying tag evidence for each other person in the same scene.

For an existing suggestion, each matching host adds 2 points, up to 6. Each matching host with only one remaining performer adds 2 more points, up to 4. Coverage of all hosts adds 4 points. An exclusive local match across multiple hosts adds 3 more points. The maximum final score is 100.

A tag alone can produce a suggestion. It cannot supply an accepted observation for evidence review. The average number of performers on the matched hosts determines the base score.

| Average number of performers | Base score |
| --- | ---: |
| At most 1.25 | 40 |
| Above 1.25 through 2.25 | 30 |
| Above 2.25 and below 4 | 25 |
| At least 4 | 20 |

Each additional matched host adds 6 points, up to 20. If the face has more than one host, add the following terms.

- 8 times the fraction of all hosts that have a match.
- 6 times the fraction of matched hosts with only one performer.
- 4 points if the same performer is the only one on all hosts.

The maximum score for a tag-only suggestion is 72.

### External reference decisions

The [decision handler](../extensions/AI.Faces/AiFaceReferenceSuggestionDecisionHandler.cs) uses negative IDs for reference suggestions. Acceptance, rejection and the combination of competing references require `cove.community.ai.faces.reference.apply`.

A rejection applies to the face and the external identity for all reviewers. Acceptance finds or creates a local performer, clears the external rejection and links the face. This action does not create a local acceptance decision for the evidence check.

**Caution.** The action to combine competing references can merge local performer records. Verify that all references identify the same person. Undo of a face merge cannot restore separate performer records.

## 3. Evidence for Review Faces

The [evidence provider](../extensions/AI.Faces/AiFaceReviewEvidenceProvider.cs) compares current candidates when Cove requests an evidence group. It repeats the comparison when Cove checks the group before a save. It does not learn from a preview.

### Inputs

1. Use active, unlinked faces with a saved suggestion for the local target performer.
2. Exclude candidates with a rejection by this reviewer, a recorded separation or a doubtful link for the target.
3. Use positive evidence from faces that this reviewer explicitly accepted for the target. The current performer link must still agree.
4. For a merged face, check the original identity key in the vector metadata. Acceptance of the surviving face alone cannot validate all transferred vectors.
5. Exclude doubtful identities from the positive evidence.
6. Compare the candidate with visible faces linked to other performers. These faces supply competing evidence.

The provider requires a separate valid vector for each candidate track. The key contains the face ID, source run ID, asset ID and track key. A repeated path and track key in another run cannot supply the missing vector.

The source is `ext:ai.faces`. The kind is `face.embed.v1` and the family is `face.v1`. The vector must have 512 finite components and a positive length. The provider excludes semantic embeddings. Candidate and positive observations need a finite original norm of at least `AnchorMinimumEmbeddingNorm` (default 16).

Missing, duplicate or incompatible candidate evidence prevents group membership. The face can remain in **Suggested**. The competitor search reads up to 512 comparable vectors per page. It does not require the competitor to have an acceptance decision or the minimum candidate norm.

### Fixed comparison limits

The [scoring code](../extensions/AI.Faces/AiFaceReviewScoring.cs) excludes all candidate assets from the positive evidence. Several tracks from one asset count as only one supporting asset for each observation.

| Quantity | Calculation | Required value |
| --- | --- | --- |
| Support for one observation | Count distinct target assets with similarity at least 0.50. | At least 1 for every observation |
| Minimum support | Use the smallest support count across all observations. | At least 3 for a strong match |
| Target score | Find the best target similarity for each observation. Use the smallest of these best scores. | At least 0.55 for a strong match |
| Competitor score | Use the highest similarity between any candidate observation and any valid competitor vector. The lower limit is zero. | Less than 0.48 |
| Lead | Subtract the competitor score from the target score. | At least 0.12 |

Without a valid competitor vector, the provider returns no match. The comparison needs evidence from at least one other performer. If the competitor score reaches 0.48 or the lead falls below 0.12, the provider excludes the candidate. A single weak observation can exclude the complete face.

A candidate that passes the general checks but misses either strong limit qualifies for **Limited evidence**. A strong match goes to **Shared media** if the candidate shares a host with another linked or suggested face for this performer. An excluded common asset also sets the shared flag. The check includes faces outside the current page and selection. Other strong matches go to **Strong matches**.

| Target score | Minimum support | Competitor score | Shared media | Result |
| ---: | ---: | ---: | --- | --- |
| 0.60 | 3 | 0.42 | No | Strong matches |
| 0.60 | 3 | 0.42 | Yes | Shared media |
| 0.60 | 2 | 0.42 | No | Limited evidence |
| 0.54 | 3 | 0.35 | No | Limited evidence |
| 0.60 | 3 | 0.48 | No | No evidence group. The competitor reached the limit. |
| 0.56 | 3 | 0.46 | No | No evidence group. The lead is only 0.10. |

These examples assume complete evidence and valid links. No example automatically links the face.

## 4. Combining a performer's faces

Linking faces never merges them. A few faces per performer is normal: each keeps snapshots of a different look and recognises it best. When the AI split one performer into many faces, run **Combine look-alike faces of performers split into many faces** (`consolidate-linked-faces`) from **Settings → Operations → Extension Tasks**. It runs once, over every performer, and nothing starts it automatically.

### Check the links first

The [merge service](../extensions/AI.Faces/AiFaceLinkedPerformerConsolidationService.cs) excludes ignored faces, merged faces, missing identity keys and faces with appearances from another provider. It checks the links again before a merge. If the links change, it makes up to three attempts for the pass.

The identity with the most observations supplies the main snapshots. For each other identity, more than half of its snapshots must resemble at least one main snapshot. The minimum similarity is `LinkedPerformerResemblanceThreshold` (default 0.30). Exactly half is insufficient.

The extension keeps doubtful links separate and remembers them while the performer link remains. A later merge can add snapshots to the main identity. Those snapshots cannot clear an earlier doubtful decision.

**Review Faces → Held apart** checks a selected performer on demand. A reviewer can confirm one merge when the normal resemblance and pair checks pass, the larger reference remains the target and at least two other files independently support the match. The checks compare the original main face key, run, track and asset on existing appearances against the embedding metadata. This permits evidence restored from its original track. Shared media and samples from absorbed faces cannot supply that independent support. Confirmation checks the pair again under the merge lock and respects recorded separations. It does not submit a library job.

### Limits of the link check

The check needs main snapshots. For a face without an identity record, the extension uses stored vectors if available. The absence of vectors alone does not mark a link as doubtful. A face without an identity can join the largest identity without a pair score if it meets the ownership and exclusion checks. This path applies to split keys or faces with extension appearances. Check the performer link carefully before you save it.

### Compare identities

The [reconciler](../extensions/AI.Faces/AiFaceIdentityReconciler.cs) checks each source snapshot against the target snapshots. It uses the mean of the two highest best scores, or the only score for a single source snapshot. The score can depend on the comparison direction.

| Condition | Default minimum | Setting |
| --- | ---: | --- |
| Different assets, general case | 0.54 | `ConsolidationSimilarityThreshold` |
| Both identities have visible faces, no common asset and no common reference | 0.70 or the general minimum, whichever is higher | `ConsolidationPromotedSimilarityThreshold` |
| Common asset | 0.72 | `ConsolidationSameAssetSimilarityThreshold` |
| Same performer after the link checks | The lower of 0.40 and the applicable minimum | `LinkedPerformerConsolidationSimilarityThreshold` |
| Difference between the best and second scores | 0.03 | `ConsolidationAmbiguityMargin` |

Only the linked face job uses the lower performer minimum. During analysis of the common asset, the minimum can decrease to the identity match threshold. This exception requires a reference on either identity or two anonymous identities that reached promotion through video evidence. The co-occurrence checks still apply.

Different performer links and recorded exclusions prevent a merge. Conflicting references also prevent a merge unless both faces have the same performer link. A lead below the configured margin normally prevents a merge. An exception applies if every close competitor also meets the merge conditions with the best identity.

A promoted identity has priority over a provisional identity. A reference usually has priority when the links do not identify the same performer. The next criteria are the observation count and then the quality score.

### Cancel a run

A cancelled run keeps the merges it finished. Start the task again to continue; performers whose faces are already combined have nothing left to merge.

## 5. Maintenance and correction

Open **Settings → Operations → Extension Tasks** for the manual tasks below. The tasks operate on the library. They do not require new AI inference.

| Task and ID | When to use it | Effect |
| --- | --- | --- |
| **Build missing face covers** (`backfill-face-covers`) | A face has no cover. | Build covers from stored samples. A video sample without a frame time can remain without a cover. |
| **Re-pick face snapshots (once, after upgrading)** (`rebuild-face-snapshots`) | Faces analysed before this version keep snapshots picked by the old rule, which represent too few appearances of the person. | Select snapshots again in groups of 200 faces. This task cannot recover a missing track vector. |
| **Combine look-alike faces of performers split into many faces** (`consolidate-linked-faces`) | A performer has many linked faces showing the same look. | Merge each performer's faces that show the same look, largest groups first. Faces that look different stay separate and are listed under **Held apart**. |
| **Add performers missing after older face merges (once, after upgrading)** (`repair-missing-merged-performers`) | A linked face appears on an image or video that does not show its performer, and AI Faces before 0.9.0 processed the library. | Add the missing performers. See [Missing performers after older merges](#missing-performers-after-older-merges). |

The [snapshot task](../extensions/AI.Faces/AiFaceAnchorRebuildService.cs) uses existing identities. It adds compatible stored vectors with a norm of at least 16 by default to the candidate set. It also keeps the existing snapshots as candidates.

The [selector](../extensions/AI.Faces/AiFaceAnchorSelector.cs) chooses up to 12 snapshots to cover different appearances at the identity match threshold. At each step, the selector prefers the snapshot that covers the most additional observations. Higher quality decides a tie. The selector fills unused positions with the best available quality.

### Missing performers after older merges

AI Faces before 0.9.0 could merge an unlinked face into a linked face and add the performer only to the item in process. The other images and videos of the merged face did not get the performer. Later versions update all of them.

1. Run **Add performers missing after older face merges (once, after upgrading)**.
2. Read the result in **Jobs**.

If items failed, read the cause in the server log. Then run the repair again.

The [repair service](../extensions/AI.Faces/AiFaceMissingPerformerRepairService.cs) uses only stored data. It selects an existing item if all these conditions are true:

- A linked face appears on the item. The face is not ignored and not merged.
- The item does not have the performer of the face.
- The `refKey` of the appearance names a different face that was merged into this face, directly or through other merges.

Cove adds the performer and records that the face link owns it. If you unlink the face, Cove removes the performer.

The task checks the items again at the start of each batch. Do not edit performers or face links while the task runs. The task skips an item in these cases:

- Cove has an ownership record for the missing performer. This record shows that a face link added the performer and that a person or a metadata update removed it later.
- The update would also add a performer that no merge explains, or remove a performer.

If a person removed a performer that a face link did not add, there is no record. The task cannot identify this case and can add the performer again.

The task saves 25 items at a time. To stop it, use **Cancel** in **Jobs**. The task completes a save that is in progress. Completed items keep their performers. Run the task again to continue.

### Reference pack maintenance

**Caution.** An import can merge faces and change their labels. Check the pack and its source before import.

Upload requires `cove.community.ai.faces.reference.upload`. Removal requires `cove.community.ai.faces.reference.delete`. An import of a reference pack starts `ai-faces-reference-import`. The extension checks existing identities against the pack. It requests new suggestions for unlinked faces. Removal of a pack also requests a new calculation.

The [reference check](../extensions/AI.Faces/AiFaceReferenceBackfillService.cs) preserves separations and different performer links. It cannot restore missing vectors.

### Correct an occurrence

**Separate** moves selected tracks on one host. The [split service](../extensions/AI.Faces/AiFaceSplitService.cs) uses a default similarity of 0.72 to suggest groups of tracks. The setting is `ConsolidationSameAssetSimilarityThreshold`. The service refuses a split that removes all appearances from the source.

**Not present** always moves the marked occurrence if the operation succeeds. The [correction service](../extensions/AI.Faces/AiFaceNotPresentService.cs) can also move occurrences on other hosts. Only these additional hosts must pass both similarity checks.

The similarity to the marked example must reach `NotPresentSplitSimilarityThreshold` (default 0.50). It must exceed the similarity to the retained identity by more than `IdentityAmbiguityMargin` (default 0.05). The extension stores the excluded hosts to prevent reassignment during a later analysis.

Both services can select an existing destination. If a mean vector is available for the group, the service requests up to 20 neighbors. It discards the source face from the results. It selects the best active face that meets `ConsolidationSimilarityThreshold` (default 0.54). Otherwise it creates a face. If the source is linked, faces of the same performer do not qualify, and the service requests more neighbors while strong matches fill the result.

If the user names a performer, only the faces of that performer can be an existing destination. Both services select the best one that meets the same threshold. If there is none, they use the new face that an earlier step of the same move created, or create one. They also remove earlier **Not present** records for the destination and the performer's other faces on the moved videos and images.

If the source is linked to a different performer, the services also search the other faces of that performer, to keep them apart from the destination. If the user names the source's own performer, both faces show the same person. A split then does not record them as different people, and **Not present** does not exclude the source from the moved videos and images.

Both operations can change performer assignments on media. **Not present** can hide the source if no appearances remain.

The [undo service](../extensions/AI.Faces/AiFaceMergeUndoService.cs) needs a merge record and recoverable evidence. It restores the recorded items that still belong to the target. It records a separation to prevent another automatic merge of the pair. A later analysis can replace the original evidence and prevent undo. Check both faces after an error.

## 6. Repair missing face evidence

An older library can contain appearances without comparison vectors. Repair adds vectors to existing tracks. It does not repeat identity assignment, link performers, merge faces or rebuild snapshots.

### Start a repair

1. Sign in as an administrator with unrestricted library access.
2. Open **Settings → Extensions → AI → AI Faces**. The page checks for missing evidence. This check does not send files to the AI server.
3. If **Repair missing face evidence** appears, check the separate counts for images and videos.
4. Check the AI Core connection and the availability of the original face models.
5. If several files need repair, select **Repair one image** or **Repair one video**. The trial uses a random file and saves valid results.
6. Check the result in **Jobs**.
7. To continue, select **Repair all images** or **Repair all videos**.
8. Check the file count before you confirm the request.
9. After the job ends, check the other media type separately.

Only one repair job can run at a time. The extension checks the number of tracks again before a bulk repair. If the count changed, refresh the preview.

### Selection and inference

The [repair service](../extensions/AI.Faces/AiFaceEvidenceRepair.cs) checks active appearances from `ext:ai.faces`. The original face key, run ID and track key must agree with the stored metadata. The host must have a completed run with model information. An existing vector with the same face, run, asset and track prevents repair. The preview counts candidates. It cannot guarantee a successful repair.

The file must still belong to the same host at the recorded path. Its modification time must not be later than the start of the original run. The repair service identifies ambiguous image paths before a trial. If the random selection has an ambiguous path, the service skips that file.

The service requests the original detector and embedder. It checks the model configuration, name, identifier and version. A different model version cannot supply replacement evidence.

| AI Core setting | Default | Repair behavior |
| --- | ---: | --- |
| `ImageBatchSize` | 288 | Send at most this many images per request. The permitted range is 1 to 1,000. Separate different model pairs. |
| `MaxInFlight` | 2 | Limit concurrent image batches. The minimum is 1. |
| `RequestTimeoutSeconds` | 900 | Limit the time for an AI server request. |

Image results must have unique asset IDs that match the requested paths. The order of the results has no effect. Video repair uses one video at a time. It uses the recorded frame interval and virtual reality setting.

### Conditions for a write

The [matcher](../extensions/AI.Faces/AiFaceEvidenceMatcher.cs) requires one original appearance and one new detection at the same location. The bounding box must match exactly. For a video, the representative frame time must also match exactly. The service uses only this detection. It does not combine neighboring frames.

The detection score must be at least 0.65 and at most 1. The embedding norm must be finite and at least 18. The detector branch and embedding must agree. The vector must have 512 components and a finite positive length.

The service takes the write lock after inference. It locks the source rows and checks the current file, face, ownership and existing vectors again. It writes the unit vector with the original keys, norm and `recovery=representative`. It commits each file separately. It requests a new suggestion calculation for the affected faces.

### Results and restart

| Result | Meaning |
| --- | --- |
| Checked | Number of files processed. One file can contain several tracks. |
| Restored | Number of missing track vectors that the service added. |
| Skipped | Number of tracks that no longer need repair or did not pass the checks. |
| Failed | Number of files with processing errors. Check the connection, models and job log. |

The service stops after three consecutive error reports. A failed image request counts as one error report. All files in that request count as failed files. The job also fails if all attempted files fail. A skip before inference does not count as an attempt.

You can review faces during repair. Saved suggestions and group membership can change. A completed repair does not guarantee that a face meets all review requirements.

To stop the job, use **Cancel** in **Jobs**. Completed files retain their vectors. After a stop or restart, open the settings page again and start a new repair if necessary. The new scan excludes completed tracks. Uncertain tracks can appear again. There is no automatic continuation from a file number.

For a rate estimate, divide the number of checked files by the elapsed time across several complete batches. Progress can stop during inference and then increase rapidly during the writes. A short sample can give an incorrect estimate.

### Technical verification

The extension uses `GET /api/ext/ai-faces/evidence/repair` for the preview and `POST` on the same path to start `ai-faces-repair-evidence`. The query parameters are `media` (`image` or `video`), `trial` and `tracks`. The [endpoints](../extensions/AI.Faces/AiFacesExtension.cs) require `Permissions.All` and empty sets for `ReadRestrictedEntityKinds` and `ReadGrantedEntityKinds`.

| Request | Response |
| --- | --- |
| GET without access | HTTP 204. The interface hides the repair control. |
| GET with access | HTTP 200 with counts by media type or the active job ID. An empty list means no candidates. |
| POST without access | HTTP 403 |
| POST with an invalid media type | HTTP 400 |
| POST with no remaining gaps for that type | HTTP 204 |
| POST with a different track count for a bulk request | HTTP 409. Refresh the preview. |
| POST after the checks pass | HTTP 202 with the new or active job ID. |

The file count uses distinct host and run pairs within each media type. A rescan can count a file again if it still has a missing track.

For regression tests, see [review evidence](../tests/AI.Extensions.Tests/AiFaceReviewEvidenceTests.cs), [linked face checks](../tests/AI.Extensions.Tests/AiFaceLinkedPerformerConsolidationServiceTests.cs), [merge undo](../tests/AI.Extensions.Tests/AiFaceMergeUndoServiceTests.cs) and [evidence repair](../tests/AI.Extensions.Tests/AiFaceEvidenceRepairTests.cs).
