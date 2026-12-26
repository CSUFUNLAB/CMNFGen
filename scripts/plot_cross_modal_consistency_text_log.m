function plot_cross_modal_consistency_text_log(outputFile, metricsFile)
% Reproduce the measured text-log consistency figure at 400 DPI.
% An optional outputFile specifies where to write the PNG.
if nargin == 0
    outputFile = fullfile(pwd, 'cross_modal_consistency_text_log.png');
end

% Measured test scores and matched-pair 95% confidence limits, in percent.
if nargin < 2
    root = fileparts(fileparts(mfilename('fullpath')));
    metricsFile = fullfile(root, 'OUTPUT', 'Experimental results', ...
        'cross_modal_consistency', 'window_evidence_21500', 'metrics.json');
end
metrics = jsondecode(fileread(metricsFile));
rows = metrics.evaluation.test;
steps = [rows.step] / 1000;
assert(isequal(steps, [5 10 15 18 21.5]), 'Expected five ordered test checkpoints.');
stats = arrayfun(@(r) r.reported.text_log, rows);
matched = 100 * [stats.value];
shuffled = 100 * [stats.control];
ciLow = 100 * [stats.lo];
ciHigh = 100 * [stats.hi];

gold = [180, 141, 20] / 255;
yellow = [243, 232, 100] / 255;
gray = [68, 68, 68] / 255;
fontName = 'DejaVu Sans';
if ~any(strcmpi(listfonts, fontName))
    fontName = 'Arial';
end

dpi = 400;
imageSize = [1622, 1357];
sizeInches = imageSize / dpi;
fig = figure('Color', 'white', 'Units', 'inches', ...
    'Position', [1, 1, sizeInches], 'PaperUnits', 'inches', ...
    'PaperPositionMode', 'manual', 'PaperPosition', [0, 0, sizeInches], ...
    'PaperSize', sizeInches, 'InvertHardcopy', 'off');
ax = axes('Parent', fig, 'Units', 'normalized', ...
    'Position', [289, 243, 1272, 955] ./ [1622, 1357, 1622, 1357], ...
    'FontName', fontName, 'FontSize', 10, 'LineWidth', 1.05, ...
    'Box', 'off', 'TickDir', 'out', 'TickLength', [0.0175, 0.0175], ...
    'XColor', 'black', 'YColor', 'black', 'Layer', 'top');
hold(ax, 'on');
xlim(ax, [4.5, 22]);
ylim(ax, [-3, 103]);
set(ax, 'XTick', steps, 'XTickLabel', {'5', '10', '15', '18', '21.5'}, ...
    'YTick', 0:20:100, 'YTickLabel', {'0', '20', '40', '60', '80', '100'});

for y = 0:20:100
    line(ax, [4.5, 22], [y, y], 'Color', [225, 225, 225] / 255, ...
        'LineWidth', 0.75);
end
patch(ax, [steps, fliplr(steps)], [ciLow, fliplr(ciHigh)], yellow, ...
    'FaceAlpha', 0.32, 'EdgeColor', 'none');
drawSeries(ax, steps, matched, '-', gold, 2, 'o', 7, yellow);
drawSeries(ax, steps, shuffled, '--', gray, 1.5, 's', 5.1, [1, 1, 1]);

% Match the borderless legend placement and marker outlines.
drawSeries(ax, [5.1, 6.8], [14.3, 14.3], '-', gold, 2, 'o', 7, yellow, 5.95);
drawSeries(ax, [5.1, 6.8], [5.65, 5.65], '--', gray, 1.5, 's', 5.1, [1, 1, 1], 5.95);
text(ax, 7.3, 14.3, 'Matched pairs', 'FontName', fontName, 'FontSize', 9.6);
text(ax, 7.3, 5.65, 'Shuffled pairs', 'FontName', fontName, 'FontSize', 9.6);

set(title(ax, 'Text–log'), 'Units', 'normalized', 'Position', [0.5, 1.10, 0], ...
    'FontSize', 13, 'FontWeight', 'normal', 'VerticalAlignment', 'middle');
set(xlabel(ax, 'Generator training steps (×10³)'), 'Units', 'normalized', ...
    'Position', [0.5, -0.184, 0], 'FontSize', 11, 'VerticalAlignment', 'middle');
set(ylabel(ax, 'Consistency (%)'), 'Units', 'normalized', ...
    'Position', [-0.18, 0.5, 0], 'FontSize', 11, 'VerticalAlignment', 'middle');

print(fig, char(outputFile), '-dpng', '-r400');
end

function drawSeries(ax, x, y, style, color, width, marker, size, fill, legendX)
line(ax, x, y, 'LineStyle', style, 'Color', color, 'LineWidth', width);
if nargin == 10
    x = legendX;
    y = y(1);
end
line(ax, x, y, 'LineStyle', 'none', 'Color', color, 'LineWidth', 1.1, ...
    'Marker', marker, 'MarkerSize', size, 'MarkerFaceColor', fill, ...
    'MarkerEdgeColor', color);
end
