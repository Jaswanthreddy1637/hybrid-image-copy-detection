% test_single_image.m
% Test script to verify all 10 operations in MATLAB on one image

clc;
clear;

input_img_path = 'C:\Users\jaswa\Downloads\Honors\dataset\ucid_original\1000.tif';
test_output_dir = 'C:\Users\jaswa\Downloads\Honors\dataset\matlab_test';

if ~exist(test_output_dir, 'dir')
    mkdir(test_output_dir);
end

fprintf('Reading image: %s\n', input_img_path);
img = imread(input_img_path);
img = imresize(img, [256, 256], 'bicubic');
imwrite(img, fullfile(test_output_dir, '1000_original.tif'));

% 1. Speckle Noise
v = 0.01;
I = double(img);
noisy_sn = I + I .* (sqrt(v) .* randn(size(I)));
noisy_sn = uint8(min(max(noisy_sn, 0), 255));
imwrite(noisy_sn, fullfile(test_output_dir, '1000_SN_0.010.tif'));

% 2. Salt and Pepper Noise
d = 0.01;
r = rand(size(img, 1), size(img, 2));
noisy_spn = img;
for c = 1:3
    ch = noisy_spn(:, :, c);
    ch(r < d/2) = 0;
    ch(r >= d/2 & r < d) = 255;
    noisy_spn(:, :, c) = ch;
end
imwrite(noisy_spn, fullfile(test_output_dir, '1000_SPN_0.010.tif'));

% 3. Gamma Correction
gamma = 1.25;
I_norm = double(img) / 255.0;
gc_img = uint8(min(max(round(255.0 * (I_norm .^ (1.0 / gamma))), 0), 255));
imwrite(gc_img, fullfile(test_output_dir, '1000_GC_1.25.tif'));

% 4. Brightness Adjustment
ba_val = 20;
ba_img = uint8(min(max(double(img) + ba_val, 0), 255));
imwrite(ba_img, fullfile(test_output_dir, '1000_BA_20.tif'));

% 5. Contrast Adjustment
ca_val = 20;
alpha = 1.0 + (ca_val / 100.0);
ca_img = uint8(min(max(round(128.0 + alpha * (double(img) - 128.0)), 0), 255));
imwrite(ca_img, fullfile(test_output_dir, '1000_CA_20.tif'));

% 6. Gaussian Low-Pass Filter
sigma = 1.0;
[x, y] = meshgrid(-1:1, -1:1);
h_glf = exp(-(x.^2 + y.^2) / (2 * sigma^2));
h_glf = h_glf / sum(h_glf(:));
glf_img = zeros(size(img));
for c = 1:3
    glf_img(:, :, c) = conv2(double(img(:, :, c)), h_glf, 'same');
end
imwrite(uint8(round(glf_img)), fullfile(test_output_dir, '1000_GLF_1.0.tif'));

% 7. JPEG Compression
temp_jpg = fullfile(test_output_dir, 'temp.jpg');
imwrite(img, temp_jpg, 'jpg', 'Quality', 50);
jc_img = imread(temp_jpg);
delete(temp_jpg);
imwrite(jc_img, fullfile(test_output_dir, '1000_JC_50.tif'));

% 8. Image Scaling
scale = 0.5;
scaled = imresize(img, scale, 'bicubic');
is_img = imresize(scaled, [256, 256], 'bicubic');
imwrite(is_img, fullfile(test_output_dir, '1000_IS_0.5.tif'));

% 9. Watermarking (StirMark high-frequency model, PSNR ~42 dB)
strength = 50;
A = (strength / 100.0) * 4.0;
rng(42);
W = (rand(size(img)) > 0.5) * 2 - 1;
we_img = uint8(min(max(round(double(img) + A * W), 0), 255));
imwrite(we_img, fullfile(test_output_dir, '1000_WE_50.tif'));

% 10. Combinatorial Operation (Rotation + Crop + Rescale)
angle = 3;
rad = angle * pi / 180;
[X, Y] = meshgrid(1:256, 1:256);
xc = 128.5; yc = 128.5;
Xr = (X - xc)*cos(rad) + (Y - yc)*sin(rad) + xc;
Yr = -(X - xc)*sin(rad) + (Y - yc)*cos(rad) + yc;
rot_img = zeros(256, 256, 3);
for c = 1:3
    rot_img(:, :, c) = interp2(X, Y, double(img(:, :, c)), Xr, Yr, 'cubic', 0);
end
crop_frac = 1.0 - (sin(abs(rad)) + cos(abs(rad)) - 1.0);
crop_sz = max(round(256 * crop_frac), 10);
y1 = round((256 - crop_sz) / 2) + 1;
cropped = rot_img(y1:y1+crop_sz-1, y1:y1+crop_sz-1, :);
co_img = imresize(cropped, [256, 256], 'bicubic');
imwrite(uint8(round(co_img)), fullfile(test_output_dir, '1000_CO_3.tif'));

fprintf('All 10 test attacks successfully generated in MATLAB!\n');
