%% SETUP_CHECK  Verifie que MATLAB a tout ce qu'il faut pour le projet.
% A lancer en premier. Il faut :
%   - MATLAB R2022b ou plus recent (R2023b+ recommande)
%   - Deep Learning Toolbox
%   - Computer Vision Toolbox
%   - Image Processing Toolbox
%   - Support package "Computer Vision Toolbox Model for Mask R-CNN Instance Segmentation"
%     (Onglet HOME > Add-Ons > chercher "Mask R-CNN")
%   - (optionnel) Parallel Computing Toolbox + GPU NVIDIA pour l'entrainement

fprintf("MATLAB version : %s\n", version);
if isMATLABReleaseOlderThan("R2022b")
    warning("Version trop ancienne : installez R2022b ou plus recent.");
end

needed = ["Deep Learning Toolbox", "Computer Vision Toolbox", "Image Processing Toolbox"];
v = ver;
installed = string({v.Name});
for k = 1:numel(needed)
    if any(installed == needed(k))
        fprintf("[OK]      %s\n", needed(k));
    else
        fprintf("[MANQUE]  %s\n", needed(k));
    end
end

% Test du modele Mask R-CNN pre-entraine
try
    net = maskrcnn("resnet50-coco"); %#ok<NASGU>
    fprintf("[OK]      Modele Mask R-CNN (resnet50-coco) disponible\n");
catch err
    fprintf("[MANQUE]  Modele Mask R-CNN : %s\n", err.message);
    fprintf("          -> Add-Ons > 'Computer Vision Toolbox Model for Mask R-CNN Instance Segmentation'\n");
end

% GPU
try
    g = gpuDevice;
    fprintf("[OK]      GPU : %s (%.1f Go)\n", g.Name, g.TotalMemory/1e9);
catch
    fprintf("[INFO]    Pas de GPU : l'inference marche sur CPU, l'entrainement sera lent.\n");
end
