tic; rng(1);  % 固定随机种子，保证结果可复现

%% ══════════════════════════════════════════════════════════════════
%% 经典LSTM: 长短期记忆神经网络
%% ══════════════════════════════════════════════════════════════════
% 模型架构：
%   直接使用LSTM网络对收盘价序列进行1步超前预测
%   不使用MEMD分解，仅使用原始收盘价数据
%% ══════════════════════════════════════════════════════════════════

%% ── 数据集配置 ────────────────────────────────────────────────────────
% 若由外部脚本预先设置datasetName则沿用，否则默认SSE
if ~exist('datasetName', 'var')
    datasetName = 'SSE_Index';
end

loaded      = load(fullfile('Benchmarks', [datasetName '.mat']));
multiSignal = loaded.data;   % N×5: [Open, Close, High, Low, Volume]

% 仅提取收盘价（第2列）
closePrice = multiSignal(:, 2);

fprintf('\n[%s] 加载完成: %d样本（仅使用收盘价）\n', ...
    datasetName, length(closePrice));

%% ── 训练/测试划分（8:2比例）──────────────────────────────────────────
splitIdx = floor(length(closePrice) * 0.8);
trainData = closePrice(1:splitIdx);           % 训练集 (80%)
testData  = closePrice(splitIdx+1:end);       % 测试集 (20%)

fprintf('[%s] 数据划分(8:2): 训练集=%d | 测试集=%d\n', ...
    datasetName, length(trainData), length(testData));

%% ── 数据归一化 ───────────────────────────────────────────────────────
% Min-Max归一化到[0,1]
mn_tr = min(trainData);
mx_tr = max(trainData);
rng_tr = mx_tr - mn_tr;
if rng_tr < eps, rng_tr = 1; end

trainDataNorm = (trainData - mn_tr) / rng_tr;
testDataNorm = (testData - mn_tr) / rng_tr;

%% ── 构建LSTM输入/输出对 ───────────────────────────────────────────────
% 1步超前预测：X(t) -> Y(t+1)
numTrainSamples = length(trainDataNorm) - 1;
numTestSamples = length(testDataNorm) - 1;

XTrain = cell(numTrainSamples, 1);
YTrain = zeros(numTrainSamples, 1);
for i = 1:numTrainSamples
    XTrain{i} = trainDataNorm(i);
    YTrain(i) = trainDataNorm(i+1);
end

XTest = cell(numTestSamples, 1);
for i = 1:numTestSamples
    XTest{i} = testDataNorm(i);
end

%% ── LSTM超参数配置 ───────────────────────────────────────────────────
lstmHiddenUnits = 50;           % LSTM隐藏单元数
maxEpochs = 100;                % 最大训练轮数
miniBatchSize = 32;             % 小批量大小
learningRate = 0.01;            % 学习率
gradientThreshold = 1;          % 梯度裁剪阈值

fprintf('[%s] [LSTM] 超参数配置:\n', datasetName);
fprintf('  隐藏单元数 = %d\n', lstmHiddenUnits);
fprintf('  最大训练轮数 = %d\n', maxEpochs);
fprintf('  小批量大小 = %d\n', miniBatchSize);
fprintf('  学习率 = %.4f\n', learningRate);
fprintf('  梯度裁剪阈值 = %.1f\n\n', gradientThreshold);

%% ════════════════════════════════════════════════════════════════════
%% LSTM模型训练
%% ════════════════════════════════════════════════════════════════════
fprintf('[%s] [LSTM] 开始训练模型...\n', datasetName);

% 定义LSTM网络架构
layers = [ ...
    sequenceInputLayer(1)
    lstmLayer(lstmHiddenUnits, 'OutputMode', 'last')
    fullyConnectedLayer(1)
    regressionLayer];

% 训练选项
options = trainingOptions('adam', ...
    'MaxEpochs', maxEpochs, ...
    'MiniBatchSize', miniBatchSize, ...
    'InitialLearnRate', learningRate, ...
    'GradientThreshold', gradientThreshold, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', 0, ...
    'Plots', 'none');

% 训练LSTM网络
net = trainNetwork(XTrain, YTrain, layers, options);

fprintf('[%s] [LSTM] 训练完成\n\n', datasetName);

%% ════════════════════════════════════════════════════════════════════
%% 预测
%% ════════════════════════════════════════════════════════════════════
fprintf('[%s] [LSTM] 开始预测...\n', datasetName);

% 在测试集上预测
YPredNorm = predict(net, XTest);

% 反归一化到原始尺度
predictedValues = double(YPredNorm * rng_tr + mn_tr);
actualValues = double(testData(2:end));

fprintf('[%s] [LSTM] 预测完成\n\n', datasetName);

%% ── 评价指标计算 ─────────────────────────────────────────────────────
testRMSE = sqrt(immse(predictedValues, actualValues));
testMAE  = mean(abs(actualValues - predictedValues));
testMAPE = mean(abs((actualValues - predictedValues) ./ actualValues) * 100);
SS_res   = sum((actualValues - predictedValues).^2);
SS_tot   = sum((actualValues - mean(actualValues)).^2);
testR2   = 1 - SS_res / SS_tot;

totalTime = toc;

%% ── 输出结果 ──────────────────────────────────────────────────────
fprintf('\n[%s] ┌─ 预测结果（测试集 %d点）─────────────────────────────┐\n', ...
    datasetName, numel(actualValues));
fprintf('[%s] │  RMSE  = %.6e\n', datasetName, testRMSE);
fprintf('[%s] │  MAE   = %.6e\n', datasetName, testMAE);
fprintf('[%s] │  MAPE  = %.4f%%\n', datasetName, testMAPE);
fprintf('[%s] │  R²    = %.6f\n', datasetName, testR2);
fprintf('[%s] │  运行时间 = %.2f 秒\n', datasetName, totalTime);
fprintf('[%s] └──────────────────────────────────────────────────────┘\n\n', datasetName);
