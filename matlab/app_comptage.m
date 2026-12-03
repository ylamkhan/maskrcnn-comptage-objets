function app_comptage()
%APP_COMPTAGE  Interface graphique pour tester le comptage avec Mask R-CNN.
%
%   Lancer :  >> app_comptage
%
%   1) Choisir le modele : "Affine Penn-Fudan (pietons)" ou "COCO pre-entraine"
%   2) Charger une image (fichier, ou image Penn-Fudan au hasard)
%   3) Regler le seuil de confiance tau
%   4) Cliquer sur "Compter"
%
%   Si l'image vient de Penn-Fudan, le nombre reel de pietons est aussi
%   affiche (lu dans PedMasks), avec l'erreur du modele.

here = fileparts(mfilename("fullpath"));
modelFile = fullfile(here, "..", "results", "maskrcnn_pennfudan.mat");
pennDir   = fullfile(here, "..", "data", "PennFudanPed", "PNGImages");

MODELES = ["Affiné Penn-Fudan (piétons)", "COCO pré-entraîné (80 classes)"];
TAU_DEF = [0.75, 0.50];        % seuils choisis sur la validation / defaut COCO

% ---------------- etat partage ----------------
S.nets   = {[], []};           % modeles charges une seule fois (cache)
S.I      = [];                 % image courante
S.name   = "";
S.gt     = NaN;                % nombre reel (si Penn-Fudan)
S.out    = [];                 % image annotee

% ---------------- fenetre ----------------
fig = uifigure(Name="Comptage d'objets — Mask R-CNN", Position=[100 80 1180 720]);
g = uigridlayout(fig, [1 2], ColumnWidth={300, "1x"}, Padding=10, ColumnSpacing=12);

% --- panneau de gauche : commandes
p = uipanel(g, Title="Paramètres", FontWeight="bold");
gl = uigridlayout(p, [16 1], RowHeight={22,26, 10, 30,30, 10, 22,44, 22,26, 10, 40, 10, 22, "1x", 30}, Padding=10, RowSpacing=4);

uilabel(gl, Text="Modèle :");
ddModel = uidropdown(gl, Items=MODELES, ValueChangedFcn=@onModel);
uilabel(gl, Text="");
uibutton(gl, Text="📂  Charger une image…", ButtonPushedFcn=@onLoadFile);
btnRand = uibutton(gl, Text="🎲  Image Penn-Fudan au hasard", ButtonPushedFcn=@onRandom);
if ~isfolder(pennDir), btnRand.Enable = "off"; end
uilabel(gl, Text="");

lblTau = uilabel(gl, Text=sprintf("Seuil de confiance τ = %.2f", TAU_DEF(1)));
sld = uislider(gl, Limits=[0.05 0.99], Value=TAU_DEF(1), MajorTicks=[0.1 0.3 0.5 0.7 0.9], ...
    ValueChangingFcn=@(~,e) set(lblTau, Text=sprintf("Seuil de confiance τ = %.2f", e.Value)), ...
    ValueChangedFcn=@(s,~) set(lblTau, Text=sprintf("Seuil de confiance τ = %.2f", s.Value)));

lblCls = uilabel(gl, Text="Classes à compter (COCO) :");
ddCls = uidropdown(gl, Items=["Toutes", "person", "car", "bus", "truck", "bicycle", ...
    "motorcycle", "bird", "dog", "cat", "sheep", "cow", "horse", "apple", "orange"], Value="Toutes");
uilabel(gl, Text="");

btnRun = uibutton(gl, Text="▶  Compter", FontSize=16, FontWeight="bold", ...
    BackgroundColor=[0.85 0.45 0.20], FontColor="white", ButtonPushedFcn=@onRun, Enable="off");
uilabel(gl, Text="");

uilabel(gl, Text="Comptage par classe :", FontWeight="bold");
tbl = uitable(gl, ColumnName=["Classe", "Nombre"], RowName={}, ColumnWidth={"1x", 70});
btnSave = uibutton(gl, Text="💾  Enregistrer le résultat…", ButtonPushedFcn=@onSave, Enable="off");

% --- panneau de droite : image + resultat
r = uigridlayout(g, [2 1], RowHeight={"1x", 60}, Padding=0, RowSpacing=8);
ax = uiaxes(r); axis(ax, "off"); ax.Toolbar.Visible = "off";
title(ax, "Chargez une image pour commencer");
res = uilabel(r, Text="", FontSize=20, FontWeight="bold", HorizontalAlignment="center", ...
    BackgroundColor=[0.13 0.17 0.27], FontColor="white");

onModel();

% ======================================================================
    function onModel(~, ~)
        k = find(MODELES == ddModel.Value);
        sld.Value = TAU_DEF(k);
        lblTau.Text = sprintf("Seuil de confiance τ = %.2f", TAU_DEF(k));
        isCoco = (k == 2);
        ddCls.Enable = matlab.lang.OnOffSwitchState(isCoco);
        lblCls.Enable = matlab.lang.OnOffSwitchState(isCoco);
    end

    function onLoadFile(~, ~)
        [f, d] = uigetfile({'*.png;*.jpg;*.jpeg;*.bmp;*.tif', 'Images'}, "Choisir une image");
        figure(fig);
        if isequal(f, 0), return; end
        setImage(fullfile(d, f));
    end

    function onRandom(~, ~)
        L = dir(fullfile(pennDir, "*.png"));
        f = L(randi(numel(L)));
        setImage(fullfile(f.folder, f.name));
    end

    function setImage(file)
        I = imread(file);
        if size(I,3) == 1, I = repmat(I, 1, 1, 3); end
        if size(I,3) == 4, I = I(:,:,1:3); end
        S.I = I;
        [~, n, e] = fileparts(file);
        S.name = string(n) + e;
        S.gt = realCount(file);
        S.out = [];
        imshow(I, Parent=ax); title(ax, S.name, Interpreter="none");
        res.Text = "";
        tbl.Data = table();
        btnRun.Enable = "on"; btnSave.Enable = "off";
    end

    function onRun(~, ~)
        k = find(MODELES == ddModel.Value);
        d = uiprogressdlg(fig, Title="Mask R-CNN", Indeterminate="on", ...
            Message="Chargement du modèle…");
        cleanup = onCleanup(@() close(d));
        try
            net = getNet(k);
            d.Message = "Détection et segmentation (≈ 7 s sur CPU)…";
            tic;
            if k == 1
                R = countAffine(net, S.I, sld.Value);
            else
                cls = string.empty;
                if ddCls.Value ~= "Toutes", cls = string(ddCls.Value); end
                R = countObjects(net, S.I, Threshold=sld.Value, Classes=cls);
            end
            t = toc;
        catch err
            uialert(fig, err.message, "Erreur");
            return
        end
        S.out = showCounts(S.I, R);
        imshow(S.out, Parent=ax); title(ax, S.name, Interpreter="none");
        tbl.Data = R.counts;

        txt = sprintf("Objets comptés : %d", R.total);
        if ~isnan(S.gt)
            err = R.total - S.gt;
            txt = txt + sprintf("   |   Réel : %d   |   Erreur : %+d", S.gt, err);
            if err == 0, res.BackgroundColor = [0.15 0.50 0.30];
            else,        res.BackgroundColor = [0.70 0.30 0.15]; end
        else
            res.BackgroundColor = [0.13 0.17 0.27];
        end
        res.Text = txt + sprintf("   |   %.1f s", t);
        btnSave.Enable = "on";
    end

    function onSave(~, ~)
        [~, n] = fileparts(S.name);
        [f, d] = uiputfile("*.png", "Enregistrer l'image annotée", n + "_compte.png");
        figure(fig);
        if isequal(f, 0), return; end
        imwrite(S.out, fullfile(d, f));
    end

    function net = getNet(k)
        if isempty(S.nets{k})
            if k == 1
                if ~isfile(modelFile)
                    error("Modèle affiné absent (%s). Lancez d'abord train_pennfudan.m.", modelFile);
                end
                L = load(modelFile, "net");
                S.nets{k} = L.net;
            else
                S.nets{k} = maskrcnn("resnet50-coco");
            end
        end
        net = S.nets{k};
    end
end

% ======================================================================
function R = countAffine(net, I, tau)
% Le modele affine a ete entraine sur des images 512x512 : on predit a
% cette taille, puis on remet masques et boites a la taille d'origine.
[H, W, ~] = size(I);
R = countObjects(net, imresize(I, [512 512]), Threshold=tau);
if R.total > 0
    R.masks = imresize(R.masks, [H W], "nearest");
    sx = W / 512; sy = H / 512;
    R.boxes = R.boxes .* [sx sy sx sy];
end
end

function n = realCount(file)
% Nombre reel de pietons si l'image a un masque Penn-Fudan, sinon NaN.
[folder, name] = fileparts(file);
maskFile = fullfile(folder, "..", "PedMasks", name + "_mask.png");
n = NaN;
if isfile(maskFile)
    M = imread(maskFile);
    n = numel(setdiff(unique(M(:)), 0));
end
end
