# User-trained post detector

Supply the project's RF-DETR Large checkpoint as `models/post_detector.pt`, or set
`USV_DETECTOR_WEIGHTS` to its absolute path. The file is not bundled or uploaded.
It detects individual quay posts; paired post positions define the entrance midpoint.
A generic COCO detector cannot reproduce these classes. The earlier YOLO berth-box
model is not the active detector. Training data and weights remain separately supplied.
