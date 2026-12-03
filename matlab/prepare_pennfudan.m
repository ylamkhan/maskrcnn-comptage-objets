function [dsTrain, dsVal, dsTest, split] = prepare_pennfudan(pfDir, targetSize)
%PREPARE_PENNFUDAN  Decoupe Penn-Fudan en train / validation / test
%   et cree les datastores pour Mask R-CNN.
%   Decoupage : 120 train, 20 validation, 30 test (graine fixe = reproductible)

if nargin < 1 || isempty(pfDir)
    pfDir = fullfile(fileparts(mfilename("fullpath")), "..", "data", "PennFudanPed");
end
if nargin < 2, targetSize = [512 512]; end

files = dir(fullfile(pfDir, "PNGImages", "*.png"));
files = string(fullfile({files.folder}, {files.name}))';
assert(numel(files) == 170, "Penn-Fudan doit contenir 170 images : lancez download_datasets.m");

rng(0);
p = randperm(numel(files));
split.train = files(p(1:120));
split.val   = files(p(121:140));
split.test  = files(p(141:170));

mk = @(f) transform(arrayDatastore(f), @(c) pennFudanRead(c{1}, targetSize));
dsTrain = mk(split.train);
dsVal   = mk(split.val);
dsTest  = mk(split.test);
end
