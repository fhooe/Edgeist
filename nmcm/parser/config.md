## Layout description of the NMCF model format, layout 3
## GENERATED from nmcm_common.nmcf.layout (render_config_md); the tables there are authoritative.
## The C++ runtime reads fixed structures: this file documents them and is checked against the
## tables when it is passed to the parser with --config. Only the version can be chosen freely,
## and its major number selects the layout (00 to 02: layout 2, 03: layout 3).
##
## Syntax: '# Name' starts a section, '##' lines are comments.
## One line per field: Idx. Name: Amount * Datatype (Amount is optional, default 1;
## 0 marks an array of variable length). All structures are packed, little endian.

# Config-Info
- version: 03.00.00
## Type of the id in front of every layer header
- id: uint8_t
## Type of one entry of every offset table
- Offset_Table: uint32_t

# Offset_Table
## Offsets of the parameter blocks of a layer (used below as datatype Offset_Table_t).
## Trainable offsets address the trainable image, all others the layer blob.
1. pruningMaskOffset: Offset_Table
2. weightsMaskOffset: Offset_Table
3. weightsTrainableOffset: Offset_Table
4. weightsFrozenOffset: Offset_Table
5. biasMaskOffset: Offset_Table
6. biasTrainableOffset: Offset_Table
7. biasFrozenOffset: Offset_Table

# Header
1. headerSize: uint16_t
2. magicNumber: uint32_t
3. version: 8 * uint8_t
4. layerNrs: uint16_t
5. channelsIn: uint16_t
6. dimensionInputX: uint32_t
7. dimensionInputY: uint32_t
8. channelsOut: uint16_t
9. dimensionOutputX: uint32_t
10. dimensionOutputY: uint32_t
11. inputScale: float32_t
12. inputZeroPoint: int16_t
13. flags: uint16_t
14. layerOffsetTable: Anzahl_Schichten * uint32_t

# Linear
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. dataEncoding: uint8_t
7. biasEncoding: uint8_t
8. activation: uint8_t
9. weightsAmountFrozen: uint32_t
10. weightsAmountTrainable: uint32_t
11. biasAmountFrozen: uint16_t
12. biasAmountTrainable: uint32_t
13. Offset_Table: Offset_Table_t
14. outputScale: float32_t
15. outputZeroPoint: int16_t
16. weightScaleCount: uint16_t
17. weightScalesOffset: uint32_t
18. predecessors: 0 * uint16_t

# Flatten
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. outputScale: float32_t
7. outputZeroPoint: int16_t
8. weightScaleCount: uint16_t
9. weightScalesOffset: uint32_t
10. predecessors: 0 * uint16_t

# Conv2d
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionInputY: uint32_t
6. dimensionOutputX: uint32_t
7. dimensionOutputY: uint32_t
8. channelsIn: uint16_t
9. channelsOut: uint16_t
10. kernelSize: 2 * uint8_t
11. padding: 2 * uint8_t
12. stride: 2 * uint8_t
13. dilation: 2 * uint8_t
14. groups: uint16_t
15. dataEncoding: uint8_t
16. biasEncoding: uint8_t
17. activation: uint8_t
18. weightsAmountFrozen: uint32_t
19. weightsAmountTrainable: uint32_t
20. biasAmountFrozen: uint16_t
21. biasAmountTrainable: uint32_t
22. Offset_Table: Offset_Table_t
23. outputScale: float32_t
24. outputZeroPoint: int16_t
25. weightScaleCount: uint16_t
26. weightScalesOffset: uint32_t
27. predecessors: 0 * uint16_t

# Dropout
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. dropoutRate: float32_t
7. outputScale: float32_t
8. outputZeroPoint: int16_t
9. weightScaleCount: uint16_t
10. weightScalesOffset: uint32_t
11. predecessors: 0 * uint16_t

# MaxPool2d
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionInputY: uint32_t
6. dimensionOutputX: uint32_t
7. dimensionOutputY: uint32_t
8. channelsIn: uint16_t
9. channelsOut: uint16_t
10. kernelSize: uint8_t
11. padding: uint8_t
12. stride: uint8_t
13. dilation: uint8_t
14. outputScale: float32_t
15. outputZeroPoint: int16_t
16. weightScaleCount: uint16_t
17. weightScalesOffset: uint32_t
18. predecessors: 0 * uint16_t

# ReLU
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. outputScale: float32_t
7. outputZeroPoint: int16_t
8. weightScaleCount: uint16_t
9. weightScalesOffset: uint32_t
10. predecessors: 0 * uint16_t

# Softmax
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. outputScale: float32_t
7. outputZeroPoint: int16_t
8. weightScaleCount: uint16_t
9. weightScalesOffset: uint32_t
10. predecessors: 0 * uint16_t

# AdaptiveAvgPool1d
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. channelsIn: uint16_t
7. channelsOut: uint16_t
8. outputScale: float32_t
9. outputZeroPoint: int16_t
10. weightScaleCount: uint16_t
11. weightScalesOffset: uint32_t
12. predecessors: 0 * uint16_t

# AdaptiveAvgPool2d
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionInputY: uint32_t
6. dimensionOutputX: uint32_t
7. dimensionOutputY: uint32_t
8. channelsIn: uint16_t
9. channelsOut: uint16_t
10. outputScale: float32_t
11. outputZeroPoint: int16_t
12. weightScaleCount: uint16_t
13. weightScalesOffset: uint32_t
14. predecessors: 0 * uint16_t

# BatchNorm1d
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. dataEncoding: uint8_t
7. weightsAmountFrozen: uint32_t
8. weightsAmountTrainable: uint32_t
9. biasAmountFrozen: uint16_t
10. biasAmountTrainable: uint32_t
11. Offset_Table: Offset_Table_t
12. outputScale: float32_t
13. outputZeroPoint: int16_t
14. weightScaleCount: uint16_t
15. weightScalesOffset: uint32_t
16. predecessors: 0 * uint16_t

# BatchNorm2d
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. channelsIn: uint16_t
7. channelsOut: uint16_t
8. dataEncoding: uint8_t
9. weightsAmountFrozen: uint32_t
10. weightsAmountTrainable: uint32_t
11. biasAmountFrozen: uint16_t
12. biasAmountTrainable: uint32_t
13. Offset_Table: Offset_Table_t
14. outputScale: float32_t
15. outputZeroPoint: int16_t
16. weightScaleCount: uint16_t
17. weightScalesOffset: uint32_t
18. predecessors: 0 * uint16_t

# ReLU6
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. outputScale: float32_t
7. outputZeroPoint: int16_t
8. weightScaleCount: uint16_t
9. weightScalesOffset: uint32_t
10. predecessors: 0 * uint16_t

# Sigmoid
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. outputScale: float32_t
7. outputZeroPoint: int16_t
8. weightScaleCount: uint16_t
9. weightScalesOffset: uint32_t
10. predecessors: 0 * uint16_t

# Tanh
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. outputScale: float32_t
7. outputZeroPoint: int16_t
8. weightScaleCount: uint16_t
9. weightScalesOffset: uint32_t
10. predecessors: 0 * uint16_t

# HardSigmoid
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. outputScale: float32_t
7. outputZeroPoint: int16_t
8. weightScaleCount: uint16_t
9. weightScalesOffset: uint32_t
10. predecessors: 0 * uint16_t

# HardSwish
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionOutputX: uint32_t
6. outputScale: float32_t
7. outputZeroPoint: int16_t
8. weightScaleCount: uint16_t
9. weightScalesOffset: uint32_t
10. predecessors: 0 * uint16_t

# Add
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionInput2X: uint32_t
6. channels: uint16_t
7. activation: uint8_t
8. reserved: uint8_t
9. outputScale: float32_t
10. outputZeroPoint: int16_t
11. weightScaleCount: uint16_t
12. weightScalesOffset: uint32_t
13. predecessors: 0 * uint16_t

# Mul
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. dimensionInputX: uint32_t
5. dimensionInput2X: uint32_t
6. channels: uint16_t
7. activation: uint8_t
8. reserved: uint8_t
9. outputScale: float32_t
10. outputZeroPoint: int16_t
11. weightScaleCount: uint16_t
12. weightScalesOffset: uint32_t
13. predecessors: 0 * uint16_t

# LSTM
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. inputSize: uint16_t
5. hiddenSize: uint16_t
6. timeSteps: uint32_t
7. flags: uint8_t
8. dataEncoding: uint8_t
9. biasEncoding: uint8_t
10. reserved: uint8_t
11. weightsAmountFrozen: uint32_t
12. weightsAmountTrainable: uint32_t
13. biasAmountFrozen: uint32_t
14. biasAmountTrainable: uint32_t
15. Offset_Table: Offset_Table_t
16. outputScale: float32_t
17. outputZeroPoint: int16_t
18. weightScaleCount: uint16_t
19. weightScalesOffset: uint32_t
20. predecessors: 0 * uint16_t

# GRU
2. layerNr: uint16_t
3. predecessorNr: uint8_t
4. inputSize: uint16_t
5. hiddenSize: uint16_t
6. timeSteps: uint32_t
7. flags: uint8_t
8. dataEncoding: uint8_t
9. biasEncoding: uint8_t
10. reserved: uint8_t
11. weightsAmountFrozen: uint32_t
12. weightsAmountTrainable: uint32_t
13. biasAmountFrozen: uint32_t
14. biasAmountTrainable: uint32_t
15. Offset_Table: Offset_Table_t
16. outputScale: float32_t
17. outputZeroPoint: int16_t
18. weightScaleCount: uint16_t
19. weightScalesOffset: uint32_t
20. predecessors: 0 * uint16_t
