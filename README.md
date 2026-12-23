# Cricket Player Detection, Tracking and Movement Analysis

Computer vision on a short cricket training video: find every person in each frame, follow each one with a stable ID, and measure how far and how fast they move.

![Tracking demo](tracking_demo.gif)

## What it does

1. **Detection (YOLO11).** A pretrained YOLO11n model finds people and the ball in each of the 211 frames (4K video, 25 fps, 8.4 seconds).
2. **Tracking (ByteTrack).** ByteTrack links the boxes from frame to frame and gives each person an ID that stays the same across the clip.
3. **Movement analysis.** For each ID, I take the feet position (bottom centre of the box), smooth the box jitter with a rolling median, and compute distance and speed.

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

## Limitations

- **Pixels to metres is approximate.** The clip doesn't show the whole pitch, so I use each person's own height as a ruler (assuming about 1.65 m when standing). This overestimates distance for someone who crouches, like the wicketkeeper. A better method is a homography from known pitch points (the stumps are 20.12 m apart).
- **One short clip.** The numbers describe 8 seconds of a training session, not a match.
- **Players and other people are not separated yet.** The man on the right is probably a coach, not a player.

## Next steps

- Fine-tune YOLO on labelled cricket ball images to fix ball detection.
- Separate players from other people (team colours with k-means).
- Proper pixel-to-metre conversion with a homography.
- Run on longer clips and compare players.

## Tech stack

Python, Ultralytics YOLO11, ByteTrack, OpenCV, pandas, NumPy, Matplotlib, FFmpeg, Google Colab (T4 GPU).

## Files

- `cricket_tracking.ipynb`: the full notebook (detection, tracking, movement analysis)
- `player_summary.csv`: distance and top speed per person
- `player_positions.csv`: smoothed feet position, step and speed for every frame
- `player_paths.png`: paths drawn on the first frame
- `tracking_demo.gif`: 4 seconds of the tracked video

## How to run

Open the notebook in Google Colab, choose a GPU runtime, upload a video, and run the cells in order. The notebook installs Ultralytics itself.

## Video credit

Cricket training video from Pexels (video 17372432), free to use under the Pexels license.
