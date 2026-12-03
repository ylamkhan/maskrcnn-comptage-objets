%% DOWNLOAD_DATASETS  Telecharge les jeux de donnees du projet dans ../data
%   1) Penn-Fudan Pedestrian (~53 Mo)  -> affinage + evaluation du comptage
%   2) COCO val2017 images (~1 Go) + annotations (~241 Mo) -> evaluation
% Mettez downloadCOCO = false si vous avez peu de place / une connexion lente.

downloadCOCO = true;
dataDir = fullfile(fileparts(mfilename("fullpath")), "..", "data");
if ~isfolder(dataDir), mkdir(dataDir); end

%% 1. Penn-Fudan
pfDir = fullfile(dataDir, "PennFudanPed");
if ~isfolder(pfDir)
    url = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip";
    zipFile = fullfile(dataDir, "PennFudanPed.zip");
    disp("Telechargement de Penn-Fudan...");
    websave(zipFile, url);
    unzip(zipFile, dataDir);
    delete(zipFile);
end
fprintf("Penn-Fudan : %d images\n", numel(dir(fullfile(pfDir, "PNGImages", "*.png"))));

%% 2. COCO val2017
if downloadCOCO
    cocoDir = fullfile(dataDir, "coco");
    if ~isfolder(fullfile(cocoDir, "val2017"))
        mkdir(cocoDir);
        disp("Telechargement des images COCO val2017 (~1 Go)...");
        z = fullfile(cocoDir, "val2017.zip");
        websave(z, "http://images.cocodataset.org/zips/val2017.zip");
        unzip(z, cocoDir); delete(z);
    end
    if ~isfile(fullfile(cocoDir, "annotations", "instances_val2017.json"))
        disp("Telechargement des annotations COCO (~241 Mo)...");
        z = fullfile(cocoDir, "annotations_trainval2017.zip");
        websave(z, "http://images.cocodataset.org/annotations/annotations_trainval2017.zip");
        unzip(z, cocoDir); delete(z);
    end
    fprintf("COCO val2017 : %d images\n", numel(dir(fullfile(cocoDir, "val2017", "*.jpg"))));
end
disp("Termine.");
