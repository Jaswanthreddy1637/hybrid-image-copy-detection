% generate_full_matlab_dataset.m
% ==============================================================================
% Script to generate the complete 100,350 image benchmark dataset in MATLAB
% per Section 4.1 of Yu, Tang et al. (ACM TOMM 2024):
% "Robust Hashing with Deep Features and Meixner Moments for Image Copy Detection"
%
% 1,338 original images x 75 variants (74 attacks + 1 original) = 100,350 images
% ==============================================================================

clc;
clear;

input_dir  = 'C:\Users\jaswa\Downloads\Honors\dataset\ucid_original';
output_dir = 'C:\Users\jaswa\Downloads\Honors\dataset\ucid_matlab_manipulated';

if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

% Get all original images
files = dir(fullfile(input_dir, '*.tif'));
num_images = length(files);
fprintf('Found %d original UCID images in: %s\n', num_images, input_dir);
fprintf('Output directory: %s\n', output_dir);
fprintf('Starting MATLAB dataset generation...\n\n');

% Precompute GLF kernels for the 8 sigmas: 0.3 to 1.0 (step 0.1)
glf_sigmas = 0.3:0.1:1.0;
glf_kernels = cell(length(glf_sigmas), 1);
[x_grid, y_grid] = meshgrid(-1:1, -1:1);
for s_idx = 1:length(glf_sigmas)
    s = glf_sigmas(s_idx);
    h = exp(-(x_grid.^2 + y_grid.^2) / (2 * s^2));
    glf_kernels{s_idx} = h / sum(h(:));
end

% Precompute rotation grids and crop parameters for CO (10 angles)
co_angles = [1, -1, 2, -2, 3, -3, 4, -4, 5, -5];
[X_base, Y_base] = meshgrid(1:256, 1:256);
xc = 128.5; yc = 128.5;

co_data = cell(length(co_angles), 1);
for a_idx = 1:length(co_angles)
    ang = co_angles(a_idx);
    rad = ang * pi / 180;
    Xr = (X_base - xc) * cos(rad) + (Y_base - yc) * sin(rad) + xc;
    Yr = -(X_base - xc) * sin(rad) + (Y_base - yc) * cos(rad) + yc;
    crop_frac = 1.0 - (sin(abs(rad)) + cos(abs(rad)) - 1.0);
    crop_sz = max(round(256 * crop_frac), 10);
    y1 = round((256 - crop_sz) / 2) + 1;
    co_data{a_idx}.Xr = Xr;
    co_data{a_idx}.Yr = Yr;
    co_data{a_idx}.y1 = y1;
    co_data{a_idx}.crop_sz = crop_sz;
    co_data{a_idx}.angle = ang;
end

% Parameter definitions
sn_variances   = 0.001:0.001:0.010;                         % 10
spn_densities  = 0.001:0.001:0.010;                         % 10
gc_values      = [1.25, 1.10, 0.90, 0.75];                  % 4
ba_values      = [20, -20, 10, -10];                        % 4
ca_values      = [20, -20, 10, -10];                        % 4
jc_qualities   = 30:10:100;                                 % 8
is_scales      = [0.5, 0.75, 0.9, 1.1, 1.5, 2.0];          % 6
we_strengths   = 10:10:100;                                 % 10

% Fixed watermark pattern generator
rng(42);
W_fixed = (rand(256, 256, 3) > 0.5) * 2 - 1;

tic;
skipped_count = 0;
processed_count = 0;

for img_idx = 1:num_images
    fname = files(img_idx).name;
    [~, base_id, ~] = fileparts(fname);
    
    % Auto-resume check: check if last file already exists
    last_file = fullfile(output_dir, sprintf('%s_CO_5.tif', base_id));
    if exist(last_file, 'file')
        skipped_count = skipped_count + 1;
        continue;
    end
    
    % Read and standardize to 256 x 256 RGB
    img_path = fullfile(input_dir, fname);
    img = imread(img_path);
    if size(img, 3) == 1
        img = repmat(img, [1, 1, 3]);
    end
    img = imresize(img, [256, 256], 'bicubic');
    
    % Save reference original
    imwrite(img, fullfile(output_dir, sprintf('%s_original.tif', base_id)));
    
    img_d = double(img);
    
    % 1. Speckle Noise (10)
    for v = sn_variances
        noise = sqrt(v) * randn(256, 256, 3);
        noisy = uint8(min(max(img_d + img_d .* noise, 0), 255));
        imwrite(noisy, fullfile(output_dir, sprintf('%s_SN_%.3f.tif', base_id, v)));
    end
    
    % 2. Salt-and-Pepper Noise (10)
    for d = spn_densities
        r = rand(256, 256);
        noisy_spn = img;
        for c = 1:3
            ch = noisy_spn(:, :, c);
            ch(r < d/2) = 0;
            ch(r >= d/2 & r < d) = 255;
            noisy_spn(:, :, c) = ch;
        end
        imwrite(noisy_spn, fullfile(output_dir, sprintf('%s_SPN_%.3f.tif', base_id, d)));
    end
    
    % 3. Gamma Correction (4)
    I_norm = img_d / 255.0;
    for g = gc_values
        if g == 0.9 || g == 1.1
            g_str = sprintf('%.1f', g);
        else
            g_str = sprintf('%.2f', g);
        end
        gc_img = uint8(min(max(round(255.0 * (I_norm .^ (1.0 / g))), 0), 255));
        imwrite(gc_img, fullfile(output_dir, sprintf('%s_GC_%s.tif', base_id, g_str)));
    end
    
    % 4. Brightness Adjustment (4)
    for ba = ba_values
        ba_img = uint8(min(max(img_d + ba, 0), 255));
        imwrite(ba_img, fullfile(output_dir, sprintf('%s_BA_%d.tif', base_id, ba)));
    end
    
    % 5. Contrast Adjustment (4)
    for ca = ca_values
        alpha = 1.0 + (ca / 100.0);
        ca_img = uint8(min(max(round(128.0 + alpha * (img_d - 128.0)), 0), 255));
        imwrite(ca_img, fullfile(output_dir, sprintf('%s_CA_%d.tif', base_id, ca)));
    end
    
    % 6. Gaussian Low-Pass Filter (8)
    for s_idx = 1:length(glf_sigmas)
        s = glf_sigmas(s_idx);
        h_glf = glf_kernels{s_idx};
        glf_img = zeros(256, 256, 3);
        for c = 1:3
            glf_img(:, :, c) = conv2(img_d(:, :, c), h_glf, 'same');
        end
        imwrite(uint8(round(glf_img)), fullfile(output_dir, sprintf('%s_GLF_%.1f.tif', base_id, s)));
    end
    
    % 7. JPEG Compression (8)
    temp_jpg = fullfile(output_dir, sprintf('temp_%s.jpg', base_id));
    for q = jc_qualities
        imwrite(img, temp_jpg, 'jpg', 'Quality', q);
        jc_img = imread(temp_jpg);
        imwrite(jc_img, fullfile(output_dir, sprintf('%s_JC_%d.tif', base_id, q)));
    end
    if exist(temp_jpg, 'file')
        delete(temp_jpg);
    end
    
    % 8. Image Scaling (6)
    for s = is_scales
        if s == 0.5 || s == 1.5 || s == 2.0
            s_str = sprintf('%.1f', s);
        else
            s_str = sprintf('%g', s);
        end
        scaled = imresize(img, s, 'bicubic');
        is_img = imresize(scaled, [256, 256], 'bicubic');
        imwrite(is_img, fullfile(output_dir, sprintf('%s_IS_%s.tif', base_id, s_str)));
    end
    
    % 9. Watermark Embedding (10) - StirMark imperceptible model (PSNR ~42 dB)
    for we_s = we_strengths
        A = (we_s / 100.0) * 4.0;
        we_img = uint8(min(max(round(img_d + A * W_fixed), 0), 255));
        imwrite(we_img, fullfile(output_dir, sprintf('%s_WE_%d.tif', base_id, we_s)));
    end
    
    % 10. Combinatorial Operation (10) - Rotation + Crop + Rescale
    for a_idx = 1:length(co_angles)
        ang = co_data{a_idx}.angle;
        Xr = co_data{a_idx}.Xr;
        Yr = co_data{a_idx}.Yr;
        y1 = co_data{a_idx}.y1;
        crop_sz = co_data{a_idx}.crop_sz;
        
        rot_img = zeros(256, 256, 3);
        for c = 1:3
            rot_img(:, :, c) = interp2(X_base, Y_base, img_d(:, :, c), Xr, Yr, 'cubic', 0);
        end
        cropped = rot_img(y1:y1+crop_sz-1, y1:y1+crop_sz-1, :);
        co_img = imresize(cropped, [256, 256], 'bicubic');
        imwrite(uint8(round(co_img)), fullfile(output_dir, sprintf('%s_CO_%d.tif', base_id, ang)));
    end
    
    processed_count = processed_count + 1;
    
    if mod(processed_count, 25) == 0 || img_idx == num_images
        elapsed = toc;
        rate = processed_count / elapsed;
        eta = (num_images - (skipped_count + processed_count)) / max(rate, 0.01);
        fprintf('[%4d / %4d] Processed: %s (%.1f img/s, ETA: %.1f min)\n', ...
            img_idx, num_images, base_id, rate, eta / 60);
    end
end

fprintf('\nDone! Total images processed: %d (Skipped: %d)\n', processed_count, skipped_count);
fprintf('Total files in output directory: %d\n', length(dir(fullfile(output_dir, '*.tif'))));
