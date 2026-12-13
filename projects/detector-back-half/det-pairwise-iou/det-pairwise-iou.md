## Why IoU

IoU is 1 when two boxes are identical and 0 when they do not overlap, whatever their size. That makes one threshold, such as 0.5, mean the same thing for a small object and a large one.

## Small boxes are harsh

Shifting a box by 2 pixels costs a 10 by 10 box much more IoU than a 100 by 100 box. Small objects are therefore the first to fail strict thresholds such as 0.75.

## Format bugs are silent

A box in the wrong format still looks like four reasonable numbers. Reading COCO's [x, y, w, h] as [x1, y1, x2, y2] produces boxes that are the wrong size and sometimes inside out, and nothing crashes. Converting at one clearly named boundary is the cure.