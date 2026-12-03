%% COUNT_VIDEO  Compte les objets image par image dans une video
% et produit une video annotee + la courbe du nombre d'objets dans le temps.

clear; close all; clc;
addpath(fileparts(mfilename("fullpath")));

%% Parametres
videoIn  = "visiontraffic.avi";             % video d'exemple fournie avec MATLAB
videoOut = "../results/video_count.avi";   % MPEG-4 non disponible sous Linux
classes  = "car";
tau      = 0.6;
step     = 5;     % on traite 1 image sur 'step' (Mask R-CNN est lent sur CPU)

%% Traitement
net = maskrcnn("resnet50-coco");
vr = VideoReader(videoIn);
if ~isfolder("../results"), mkdir("../results"); end
vw = VideoWriter(videoOut, "Motion JPEG AVI");
vw.FrameRate = vr.FrameRate / step;
open(vw);

t = []; nb = []; f = 0;
while hasFrame(vr)
    I = readFrame(vr);
    f = f + 1;
    if mod(f-1, step) ~= 0, continue; end
    R = countObjects(net, I, Threshold=tau, Classes=classes);
    writeVideo(vw, showCounts(I, R));
    t(end+1)  = vr.CurrentTime; %#ok<SAGROW>
    nb(end+1) = R.total;        %#ok<SAGROW>
    fprintf("t = %5.1f s : %d %s\n", t(end), nb(end), classes);
end
close(vw);

figure; plot(t, nb, "-", LineWidth=1.5); grid on;
xlabel("Temps (s)"); ylabel("Nombre de " + classes);
title("Comptage au cours de la video");
fprintf("Video annotee : %s\n", videoOut);
