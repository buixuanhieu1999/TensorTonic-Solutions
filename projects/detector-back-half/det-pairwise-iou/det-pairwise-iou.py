import torch


def pairwise_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor, box_format: str) -> torch.Tensor:
    """
    Returns the (N, M) float64 IoU matrix between two sets of boxes in the given format.
    """

    boxes_a = boxes_a.to(torch.float64)
    boxes_b = boxes_b.to(torch.float64)

    
    def convert(boxes):
        if box_format == "xyxy":
            return boxes

        elif box_format == "xywh":
            return torch.cat([
                boxes[:, :2],
                boxes[:, :2] + boxes[:, 2:]
            ], dim=1)

        elif box_format == "cxcywh":
            center = boxes[:, :2]
            wh = boxes[:, 2:]

            return torch.cat([
                center - wh / 2,
                center + wh / 2
            ], dim=1)

        else:
            raise ValueError("Invalid box format")

    a = convert(boxes_a)
    b = convert(boxes_b)

    
    area_a = torch.prod(
        (a[:, 2:] - a[:, :2]).clamp(min=0), dim=1
    )

    area_b = torch.prod(
        (b[:, 2:] - b[:, :2]).clamp(min=0), dim=1
    )

    
    top_left = torch.maximum(
        a[:, None, :2],
        b[None, :, :2]
    )

    bottom_right = torch.minimum(
        a[:, None, 2:],
        b[None, :, 2:]
    )


    wh = (bottom_right - top_left).clamp(min=0)

    intersection = torch.prod(wh, dim=-1)

    
    union = area_a[:, None] + area_b[None, :] - intersection

    
    denominator = torch.where(union > 0, union, 1.0)

    return intersection / denominator