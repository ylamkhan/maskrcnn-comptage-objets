function out = showCounts(I, R, titleText)
%SHOWCOUNTS  Dessine les masques, un numero par objet et le total.
%   out = showCounts(I, R)            R = sortie de countObjects
%   out = showCounts(I, R, "Titre")
%   Retourne l'image annotee (uint8) et l'affiche si aucune sortie demandee.

if nargin < 3, titleText = ""; end
if size(I,3) == 1, I = repmat(I,1,1,3); end
out = I;
N = R.total;
if N > 0
    colors = lines(N);
    out = insertObjectMask(out, R.masks, Color=colors, Opacity=0.5);
    txt = compose("%d: %s %.2f", (1:N)', string(R.labels), R.scores);
    out = insertObjectAnnotation(out, "rectangle", R.boxes, txt, ...
        FontSize=12, LineWidth=2, Color=uint8(255*colors));
end

% Ligne de resume : "Total = 5 | person: 4 | car: 1"
parts = "Total = " + N;
for k = 1:height(R.counts)
    parts = parts + " | " + R.counts.Classe(k) + ": " + R.counts.Nombre(k);
end
out = insertText(out, [10 10], parts, FontSize=18, BoxColor="black", ...
    BoxOpacity=0.6, TextColor="white");

if nargout == 0
    figure; imshow(out);
    if strlength(titleText) > 0, title(titleText, Interpreter="none"); end
    clear out
end
end
