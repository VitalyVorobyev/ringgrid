| Field | Frame and units | Direction, consumer |
|---|---|---|
| lattice | Rect, col/row, pitch 14 mm | centered on the board, x right y down |
| truth | ideal pinhole image, camera px | board to pixel by H, integers are pixel centres |
| samples | pixel area, camera px | offset from integer in (-0.5, 0.5), inverse H for scene rendering |
| proposal, center | input image, camera px | compare to truth, no camera mapper |
| isolated patch | image, camera px | known pose and centre, compare one-step displacement to zero |
| hex | 15 rows, 14/13 cells, mm | x spacing 8√3, y spacing 12, centered origin |
| crop | 166 × 166 camera px | subtract (92,157) or (222,157) from full-frame xy |
| bits | board polar angle in radians | atan2(y,x), bit 0 starts at −π, increasing clockwise, 1 means paper for standard arcs |
| roll | image rotation around optical axis | degrees in board scripts, radians in isolated seeds |
| D, σ | camera px | nominal central outer diameter before tilt and Gaussian standard deviation before pixel integration |
| display | panel pixels, origin at panel centre | pixel pitch D/P in camera px, rotation in panel plane only |
| sensor | px, centre at integer index | common frontal scale and translation, no distortion |
| fragment | px | subtract top left corner xy from sensor truth, leave board IDs unchanged |
| conic pair | local normalized xy | subtract outer ellipse centre and divide by outer major semiaxis, then invert after estimation |
