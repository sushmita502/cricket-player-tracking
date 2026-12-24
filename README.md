# Cricket Player Detection, Tracking and Movement Analysis

Computer vision on a short cricket training video: find every person in each frame, follow each one with a stable ID, and measure how far and how fast they move.

![Tracking demo](tracking_demo.gif)

## What it does

1. **Detection (YOLO11).** A pretrained YOLO11n model finds people and the ball in each of the 211 frames (4K video, 25 fps, 8.4 seconds).
2. **Tracking (ByteTrack).** ByteTrack links the boxes from frame to frame and gives each person an ID that stays the same across the clip.
3. **Movement analysis.** For each ID, I take the feet position (bottom centre of the box), smooth the box jitter with a rolling median, and compute distance and speed.
4. **Team colours (k-means).** I group people by the colour of their kit, to tell the fielding side from the others.
5. **Ball detector (fine-tuned YOLO).** I fine-tuned YOLO on labelled cricket ball images, then tested it on my own clip.

![Paths of each person](player_paths.png)

## Results

| ID | Person | Frames used | Distance | Top speed |
|---|---|---|---|---|
| 1 | Man at the right edge, probably a coach, standing still | 65 | 0.35 m | 0.8 km/h |
| 2 | Batter | 211 | 2.1 m | 1.5 km/h |
| 3 | Wicketkeeper | 211 | 3.2 m | 3.6 km/h |
| 4 | Fielder behind the batter | 211 | 4.8 m | 7.3 km/h |

Distances and speeds are estimates (see limitations). Full per-frame positions are in `player_positions.csv`.

## What I found

- **Players are easy, the ball is hard.** YOLO found the 4 people in every frame, but the ball in only 7 of 211 frames (3%). A cricket ball is tiny, fast and blurred, and the pretrained "sports ball" class was learned mostly from everyday photos of footballs and tennis balls.
- **Tracking is stable.** ByteTrack kept the same ID for the 3 fully visible players in all 211 frames. Only one short extra ID appeared, for 3 frames.
- **People cut by the frame edge give false movement.** The man on the right is partly outside the video, so his box was cut and his "feet" point jumped, drawing a false L-shaped path. I now skip boxes that touch the image edge (136 boxes). After the fix, only his numbers changed (1.2 m to 0.35 m, which matches him standing still) and the other players' results stayed identical.
- **No steps across gaps.** When a person is missing for some frames, the jump between the last and next position is not counted as movement.

## Team colours

For each person I take the kit colour from their boxes, convert it to the Lab colour space, and cluster people with k-means.

| Try | Groups found | Correct? |
|---|---|---|
| Full Lab (L, a, b), 2 groups | the coach on one side, all players on the other | No: brightness (L) split light from shadow, not team from team |
| Only a and b (colour, no brightness), 2 groups | IDs 3 and 4 (keeper and fielder, maroon kit) vs IDs 1 and 2 | **Yes**: the fielding side is separated |
| Full Lab, 3 groups | ID 1 alone, IDs 2 and 3 together, ID 4 alone | No: mixes the batter with the keeper |

**Lesson:** drop the brightness channel, so shadow and sunlight don't split one team in two. Colour alone has limits: in Test cricket both teams wear white, and umpires need their own group. Newer methods use image embeddings (for example SigLIP + UMAP + k-means) instead of average colour.

## Fine-tuning a ball detector

The pretrained model found the ball in only 3% of frames, so I fine-tuned YOLO11n on a labelled cricket ball dataset (612 images, see credits).

**Validation results:** mAP50 0.90, precision 0.96, recall 0.86. These look good.

**On my own clip it failed.** The model drew boxes in 18 of 211 frames, but 12 were a fixed spot in the trees and 6 were an object at the keeper's feet. It never found the ball in flight, and all confidences were low (0.16 to 0.22).

**Why: domain shift.** The training images come from different cameras, angles and distances than my clip, where the ball is a few blurred pixels. A good validation score only means the model works on images like its training set.

**What I'm doing about it:**

- Building a separate test set of new clips (not used for training), with a few labelled frames each, to measure precision and recall honestly.
- Dropping detections that don't move across frames (the ball always moves; the tree spot never does).
- Trying tiled inference (SAHI), so the small ball covers more pixels in each tile.

## Limitations

- **Pixels to metres is approximate.** The clip doesn't show the whole pitch, so I use each person's own height as a ruler (assuming about 1.65 m when standing). This overestimates distance for someone who crouches, like the wicketkeeper. A better method is a homography from known pitch points (the stumps are 20.12 m apart).
- **One short clip.** The numbers describe 8 seconds of a training session, not a match.
- **Team colour was tested on one clip with 4 people.** It needs more players, two teams and umpires to be a real test.

## Next steps

- Measure the ball detector on the new test clips, then add the motion filter and tiling.
- Team grouping with image embeddings, tested on a match clip with two kit colours.
- Proper pixel-to-metre conversion with a homography.
- Run on longer clips and compare players.

## Tech stack

Python, Ultralytics YOLO11, ByteTrack, Roboflow, scikit-learn (k-means), OpenCV, pandas, NumPy, Matplotlib, FFmpeg, Google Colab (T4 GPU).

## Files

- `cricket_tracking.ipynb`: the full notebook (detection, tracking, movement analysis, team colours, ball fine-tuning)
- `player_summary.csv`: distance and top speed per person
- `player_positions.csv`: smoothed feet position, step and speed for every frame
- `player_paths.png`: paths drawn on the first frame
- `tracking_demo.gif`: 4 seconds of the tracked video

## How to run

Open the notebook in Google Colab, choose a GPU runtime, upload a video, and run the cells in order. The notebook installs Ultralytics itself.

## Video credit

Cricket training video from Pexels (video 17372432), free to use under the Pexels license.

Ball dataset: "cricket_ball_track" (version 3) by balltrack-nqohw on Roboflow Universe, licensed CC BY 4.0.
