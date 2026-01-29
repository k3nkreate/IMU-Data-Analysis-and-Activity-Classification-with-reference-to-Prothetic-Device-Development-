% Load data
S = load('global_train_bundle.mat');
Xtr = S.globalTrainX; % [N × 441]
Ytr = S.globalTrainY; % categorical [N × 1]

classNames = S.classNames; % cellstr/String array
card = S.dataCard; % struct with parameters and notes

T = load('global_test_bundle.mat');
Xte = T.globalTestX;
Yte = T.globalTestY;