classdef gpuMAPMRI < handle
% gpuMAPMRI: Mean Apparent Propagator MRI (MAP-MRI) on the GPU.
%
% The normalised signal E(q) is expanded in 3D Hermite functions (Ozarslan et al. 2013) in the frame of the DTI
% eigenvectors, scaled by the DTI eigenvalues ('anisotropic', default), or in the isotropic basis of Fick et al. 2016
% ('isotropic'). The coefficients are fitted by least squares with the Laplacian regulariser of Fick et al. 2016 (weight
% fixed or by generalised cross-validation per voxel), in batches of voxels on the GPU. From the coefficients:
% RTOP, RTAP, RTPP, MSD, QIV and the non-Gaussianity (NG, NGpar, NGperp; anisotropic basis).
%
% Units: b in ms/um2, diffusion times in ms, q in 1/um, mu in um; RTOP in 1/um3, RTAP in 1/um2, RTPP in 1/um, MSD in
% um2, QIV in um5 (DIPY reports mm-based units; GACELLE = DIPY x 1e-9 (RTOP), 1e-6 (RTAP), 1e-3 (RTPP), 1e6 (MSD), 1e15 (QIV)).
%
% References
%   Ozarslan E, et al. Mean apparent propagator (MAP) MRI: a novel diffusion imaging method for mapping tissue
%     microstructure. NeuroImage 2013;78:16-32. doi:10.1016/j.neuroimage.2013.04.016
%   Fick RHJ, Wassermann D, Caruyer E, Deriche R. MAPL: Tissue microstructure estimation using Laplacian-regularized
%     MAP-MRI and its application to HCP data. NeuroImage 2016;134:365-385. doi:10.1016/j.neuroimage.2016.03.046
%
% The basis, regularisation, cross-validation and index formulas are translated from DIPY (dipy/reconst/mapmri.py,
% version 1.8.0; Garyfallidis et al. 2014, Front Neuroinform 8:8), which is distributed under the following licence:
%
%   Copyright (c) 2008-2023, dipy developers. All rights reserved.
%   Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
%   following conditions are met:
%   * Redistributions of source code must retain the above copyright notice, this list of conditions and the
%     following disclaimer.
%   * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
%     following disclaimer in the documentation and/or other materials provided with the distribution.
%   * Neither the name of the dipy developers nor the names of any contributors may be used to endorse or promote
%     products derived from this software without specific prior written permission.
%   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
%   INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
%   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
%   SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
%   SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
%   WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
%   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
%
% Kwok-Shing Chan @ MGH
% kchan2@mgh.harvard.edu
% Date created: 25 November 2026

    properties (GetAccess = public, SetAccess = protected)
    % ===== ACQUISITION PARAMETERS (constructor) =====
        b;          % [Nb,1] b-values [ms/um2]
        g;          % [Nb,3] unit gradient directions (zeros where b = 0)
        BDELTA;     % diffusion time Delta [ms]
        smalldelta; % gradient duration delta [ms]
        tau;        % effective diffusion time Delta - delta/3 [ms]
        q;          % [Nb,1] q = sqrt(b/tau)/(2 pi) [1/um]
    end

    properties (GetAccess = public, SetAccess = protected)
    % ===== MODEL PARAMETER CONTRACT (set by updateProperty from fitting.radialOrder / basis / solver) =====
    % c1..cNc : MAP-MRI coefficients of the signal normalised by the mean b = 0 signal (E(0) = 1 after normalisation)
    % noise   : noise (mcmc only), last
    % modelParams{k} <-> ub(k) <-> lb(k) <-> startPoint(k) <-> step(k), index-aligned
        modelParams = {};
        ub          = [];
        lb          = [];
        startPoint  = [];
        step        = [];
    end

    properties
    % ===== USER-TUNABLE OPTIONS =====
        thres_bkg   = 0.01;     % voxels whose mean b = 0 signal is below thres_bkg * (99th percentile) are excluded
        b0Threshold = 0.01;     % [ms/um2] b-values at or below are b = 0
    end

    methods

        % constructor
        function this = gpuMAPMRI(b, bvec, BDELTA, smalldelta)
        % b          : b-values [ms/um2], Nb elements
        % bvec       : gradient directions, [Nb,3] or [3,Nb]
        % BDELTA     : diffusion time Delta [ms] (scalar, or one value per volume: all equal)
        % smalldelta : gradient duration delta [ms] (scalar or per volume: all equal)
            b = double(b(:));
            if max(b) > 100
                error('gpuMAPMRI:bUnit', 'b-values must be in ms/um2 (max %.0f found; 1000 s/mm2 = 1 ms/um2).', max(b));
            end
            if size(bvec, 1) == 3 && size(bvec, 2) == numel(b) && numel(b) ~= 3; bvec = bvec.'; end
            if ~isequal(size(bvec), [numel(b) 3]); error('gpuMAPMRI:bvec', 'bvec must be [Nb,3] or [3,Nb].'); end
            BDELTA = unique(double(BDELTA(:))); smalldelta = unique(double(smalldelta(:)));
            if numel(BDELTA) ~= 1 || numel(smalldelta) ~= 1
                error('gpuMAPMRI:diffusionTime', 'MAP-MRI needs one diffusion time: select the volumes of one Delta / delta.');
            end
            g = double(bvec); nrm = vecnorm(g, 2, 2); g(nrm > 0, :) = g(nrm > 0, :) ./ nrm(nrm > 0);
            g(b <= this.b0Threshold, :) = 0;
            this.b = b; this.g = g; this.BDELTA = BDELTA; this.smalldelta = smalldelta;
            this.tau = BDELTA - smalldelta / 3;
            this.q = sqrt(b / this.tau) / (2 * pi);
            nsh = numel(unique(round(b(b > this.b0Threshold), 2)));
            if nsh < 3
                warning('gpuMAPMRI:shells', 'MAP-MRI needs several shells (found %d b > 0 value(s)).', nsh);
            end
            this = this.updateProperty(gpuMAPMRI.check_set_default(struct()));
        end

        % parameter contract: c1..cNc (+ noise for mcmc), bounds widened in fit from the least-squares solution
        function this = updateProperty(this, fitting)
            Nc = size(gpuMAPMRI.index_matrix(fitting.radialOrder, fitting.basis), 1);
            this.modelParams = [arrayfun(@(k) sprintf('c%d', k), (1:Nc).', 'UniformOutput', false); {'noise'}];
            this.ub          = [2 * ones(Nc, 1); 1];
            this.lb          = [-2 * ones(Nc, 1); 0.001];
            this.startPoint  = [1; zeros(Nc - 1, 1); 0.05];
            this.step        = [0.01 * ones(Nc, 1); 0.005];
            if ~strcmpi(fitting.solver, 'mcmc')
                this.modelParams(end) = []; this.ub(end) = []; this.lb(end) = []; this.startPoint(end) = []; this.step(end) = [];
            end
        end

        function display_data_model_info(this, fitting)
            disp('================================================');
            disp('Mean apparent propagator MRI (MAP-MRI)');
            disp('================================================');
            fprintf('b-values (ms/um2)              : [%s]\n', num2str(unique(round(this.b, 3)).', ' %.3f'));
            fprintf('Delta / delta / tau (ms)       : %.2f / %.2f / %.2f\n', this.BDELTA, this.smalldelta, this.tau);
            if nargin > 1
                fprintf('Basis / radial order           : %s / %d (%d coefficients)\n', fitting.basis, fitting.radialOrder, size(gpuMAPMRI.index_matrix(fitting.radialOrder, fitting.basis), 1));
                if ischar(fitting.laplacianWeight); lw = fitting.laplacianWeight; else; lw = num2str(fitting.laplacianWeight); end
                fprintf('Laplacian weight / solver      : %s / %s\n', lw, fitting.solver);
            end
        end

        %% fitting
        function out = estimate(this, data, mask, extraData, fitting, pars0)
        % data     : 4D DWI [x,y,z,Nb], one volume per b-value (constructor); magnitude or real-valued
        % mask     : 3D mask
        % extraData: not used ([] is fine; .noiseSigma / .priorLabels for mcmc_bayes)
        % fitting  : options
        %   .solver          : 'askadam' (default) | 'mcmc' (MH, ensemble; fitting.mcmcClass 'mcmc_bayes') | 'lsq'
        %                      (closed-form regularised least squares) | 'admm' (least squares with the exact
        %                      positivity constraint, batched ADMM)
        %   .radialOrder     : even, default 6
        %   .basis           : 'anisotropic' (default; DTI frame and eigenvalue scaling) | 'isotropic' (Fick 2016)
        %   .laplacianWeight : 'gcv' (default; generalised cross-validation per voxel, bounded in [1e-5, 10]) | scalar
        %                      (0 = no regularisation). The Laplacian scales with mu; it is computed with mu in mm so that
        %                      lambda has the same meaning as in DIPY and in Fick et al. 2016 (e.g. 0.2). For askadam and
        %                      mcmc the regulariser enters as Nc pseudo-measurements sqrt(lambda) L^(1/2) c = 0, so that the
        %                      L2 loss is ||M c - y||^2 + lambda c'Lc and the Gaussian likelihood has the matching prior
        %   .start           : 'prior' (default: the regularised least-squares solution) | 'admm' (the positivity-
        %                      constrained solution; default with fitting.positivity) | 'default'
        %   .dtiBmax         : [ms/um2] b-values used for the DTI step (frame and scales), default Inf (all, as DIPY)
        %   .eigenvalueThreshold : [um2/ms] lower clip of the DTI eigenvalues, default 0.1 (DIPY 1e-4 mm2/s)
        %   .compressData    : (askadam, L2) true (default): the objective ||M c - y||^2 + lambda c'Lc is rewritten exactly
        %                      as ||R c - z||^2 + const (R'R = M'M + lambda L), Nc data per voxel instead of Nb + Nc; same
        %                      minimiser, about 10x less work per iteration. false: the full data with pseudo-measurements
        %   .lambda, .regmap, .TVmode, .voxelSize : (askadam) askadam's spatial TV on the coefficients (user-defined
        %                      regularisation; off by default)
        %   .whiten          : (askadam, compressed L2) true (default): optimise w = R c, so that the data term is
        %                      ||w - z||^2 (perfectly conditioned; converges in tens of iterations, same solution); off
        %                      automatically with askadam's spatial TV (fitting.lambda > 0)
        %   .positivity      : (askadam, EXPERIMENTAL) false (default) | true: penalty on P(r) < -0.1 mm^-3 (as DIPY's
        %                      constraint) on the positivity grid, weight posWeight (100). Slow and may not converge on
        %                      large volumes; for positivity use solver 'admm' (exact).
        %   .posGridType     : (admm, askadam positivity) where P(r) >= -0.1 mm^-3 is imposed. 'dipy' (default): DIPY's
        %                      ball of radius sqrt(5) mu_max, posGrid 15 points per axis, one matrix per voxel; reproduces
        %                      DIPY. 'scaled': a ball of radius sqrt(5) posRadius (2) in units of each voxel's mu (DTI
        %                      frame), posGrid 31, one matrix for all voxels; about 10x fewer negative values on a dense
        %                      grid, but WM RTOP/RTAP differ from DIPY by up to 5-10% and admm is slower (more points)
        %   .admmIteration   : (admm) 1000 (default; 300 leaves about 9% of WM voxels unconverged). admmRho: 1
        %   .admmE0          : (admm) true (default, as DIPY): impose E(0) = 1 (B'c = 1) | false: positivity only, E(0)
        %                      free and normalised after the fit (as 'lsq' and askadam)
        % pars0    : starting points (optional), fields c1..cNc
        % out
        %   .<estimate> (final/min for askadam, lsq, admm; the mcmc metrics): c1..cNc normalised to E(0) = 1, S0 (E(0) in
        %     data units), derived: RTOP, RTAP, RTPP, MSD, QIV (both bases); NG, NGpar, NGperp (anisotropic)
        %   .lambda [x,y,z] (Laplacian weight), .mu [x,y,z,3] [um], .V1 [x,y,z,3] (DTI frame), .dti.FA, .dti.MD,
        %   .mask, .signalScale, .S0Units = 'data', .ind (index matrix)
            if nargin < 4; extraData = []; end
            if nargin < 5; fitting = struct(); end
            if nargin < 6; pars0 = []; end
            fitting = gpuMAPMRI.check_set_default(fitting);
            this    = this.updateProperty(fitting);
            this.display_data_model_info(fitting);
            if size(data, 4) ~= numel(this.b)
                error('gpuMAPMRI:dataSize', 'The data have %d volumes but the object has %d b-values.', size(data, 4), numel(this.b));
            end
            t0 = tic;
            [extraData, voxelMaps] = mcmc_bayes.take_voxel_maps(extraData);
            [y, mask, signalScale] = this.prepare_data(single(data), mask > 0);
            dims = size(mask, 1:3); iv = find(mask); Nb = numel(this.b);
            Y = reshape(y, [], Nb); Y = double(Y(iv, :)).';                              % [Nb, Nv]

            % DTI step (DIPY TensorModel 'WLS') for the whole volume: frame R and scales mu, passed to fit as voxel maps
            [evals, R] = this.dti_step(Y, fitting.dtiBmax, double(signalScale(iv)).');
            evals = max(evals, fitting.eigenvalueThreshold);
            switch fitting.basis
                case 'anisotropic'; mu = sqrt(evals * 2 * this.tau);
                case 'isotropic';   mu = repmat(gpuMAPMRI.isotropic_scale_factor(evals * 2 * this.tau), 3, 1);
            end
            put = @(v) gpuMAPMRI.to_image(v, iv, dims);
            if isempty(extraData); extraData = struct(); end
            extraData.mapmriMu = reshape(cell2mat(arrayfun(@(k) put(mu(k, :)), 1:3, 'UniformOutput', false)), [dims 3]);
            extraData.mapmriR  = zeros([dims 9], 'single');
            for k = 1:9; [r1, c1] = ind2sub([3 3], k); extraData.mapmriR(:,:,:,k) = put(reshape(R(r1, c1, :), 1, [])); end

            fitting = mcmc_bayes.voxel_maps_to_fitting(fitting, voxelMaps, mask, signalScale);
            [seg, NSegment] = utils.find_optimal_segment_3D(this, y, mask, fitting, extraData);
            if strcmpi(fitting.solver, 'mcmc') && strcmpi(fitting.mcmcClass, 'mcmc_bayes') && NSegment > 1 && mcmc_bayes.needs_single_segment(fitting)
                error('gpuMAPMRI:singleSegment', 'The mcmc_bayes prior couples voxels and needs the whole volume in one GPU call (%d segments).', NSegment);
            end
            out = [];
            for kseg = 1:NSegment
                if NSegment > 1; fprintf('Running #Segment = %d/%d \n', kseg, NSegment); end
                [dataSeg, maskSeg, extraSeg, pars0Seg] = this.slice_segment(y, mask, seg(kseg).fit, extraData, pars0);
                outSeg = this.fit(dataSeg, maskSeg, mcmc_bayes.slice_voxel_maps(fitting, seg(kseg).fit, dims), extraSeg, pars0Seg);
                outSeg = utils.crop_segment_output(outSeg, seg(kseg));
                out    = utils.restore_segment_structure(out, outSeg, seg(kseg).owned, kseg);
            end

            % coefficients normalised to E(0) = 1, S0 = E(0) in data units, indices, for every point estimate
            ind = gpuMAPMRI.index_matrix(fitting.radialOrder, fitting.basis); Nc = size(ind, 1);
            Bm  = gpuMAPMRI.b_mat(ind, fitting.basis);
            switch fitting.solver
                case 'mcmc'; src = cellstr(fitting.metric);
                otherwise;   src = {'final', 'min'};
            end
            for ks = 1:numel(src)
                if ~isfield(out, src{ks}) || ~isstruct(out.(src{ks})) || ~isfield(out.(src{ks}), 'c1'); continue; end
                C = zeros(Nc, numel(iv));
                for k = 1:Nc; v = double(gather(out.(src{ks}).(sprintf('c%d', k)))); C(k, :) = v(iv).'; end
                E0 = sum(C .* Bm, 1);
                if ~ismember(src{ks}, {'std', 'iqr'})                                     % spread metrics: no normalisation
                    C = C ./ E0;
                    for k = 1:Nc; out.(src{ks}).(sprintf('c%d', k)) = put(C(k, :)); end
                    out.(src{ks}).S0 = put(E0) .* signalScale;
                    D = gpuMAPMRI.indices(C, mu, ind, Bm, fitting.basis, R);
                    fn = fieldnames(D);
                    for k = 1:numel(fn); out.(src{ks}).derived.(fn{k}) = put(D.(fn{k})); end
                end
            end
            out.mu   = extraData.mapmriMu;
            out.V1   = extraData.mapmriR(:,:,:,1:3);
            md = mean(evals, 1); fa = sqrt(1.5 * sum((evals - md).^2, 1) ./ max(sum(evals.^2, 1), eps));
            out.dti  = struct('FA', put(fa), 'MD', put(md));
            out.mask = mask; out.signalScale = signalScale; out.S0Units = 'data'; out.ind = ind;
            fprintf('MAP-MRI (%s) fitted in %.1f s (%d voxels, %d coefficients).\n', fitting.solver, toc(t0), numel(iv), Nc);
        end

        % fit one segment: design and Laplacian matrices of the segment's voxels, regularised least squares (start), then
        % the solver
        function out = fit(this, data, mask, fitting, extraData, pars0)
            if nargin < 6; pars0 = []; end
            fitting = gpuMAPMRI.check_set_default(fitting);
            this    = this.updateProperty(fitting);
            dims = size(mask, 1:3); iv = find(mask); Nv = numel(iv); Nb = numel(this.b);
            ind  = gpuMAPMRI.index_matrix(fitting.radialOrder, fitting.basis); Nc = size(ind, 1);
            Y    = reshape(double(data), [], Nb); Y = Y(iv, :).';                       % [Nb, Nv]
            mu   = reshape(double(extraData.mapmriMu), [], 3); mu = mu(iv, :).';
            mu(:, ~all(mu > 0, 1)) = sqrt(2 * this.tau * fitting.eigenvalueThreshold);  % voxels without a DTI fit (memory probe)
            Rv   = reshape(double(extraData.mapmriR), [], 9); Rv = reshape(Rv(iv, :).', 3, 3, Nv);
            Rv(:, :, ~any(reshape(Rv, 9, []), 1)) = repmat(eye(3), 1, 1, nnz(~any(reshape(Rv, 9, []), 1)));
            [M, LR] = this.design(ind, fitting, mu, Rv);                                  % [Nb,Nc,Nv], [Nc,Nc,Nv]
            yg   = gpuArray(reshape(Y, Nb, 1, Nv));
            MtM  = pagemtimes(M, 'transpose', M, 'none'); Mty = pagemtimes(M, 'transpose', yg, 'none');
            if ischar(fitting.laplacianWeight)
                lw = gpuMAPMRI.gcv_batch(M, MtM, Mty, yg, LR);
            else
                lw = fitting.laplacianWeight * ones(1, 1, Nv, 'like', MtM);
            end
            cLS = reshape(pagemldivide(MtM + lw .* LR, Mty), Nc, Nv);                     % regularised least squares
            names = this.modelParams(1:Nc);
            toMaps = @(C) cell2struct(arrayfun(@(k) gpuMAPMRI.to_image(gather(C(k, :)), iv, dims), (1:Nc).', 'UniformOutput', false), names, 1);
            switch fitting.solver
                case 'lsq'
                    out.final = toMaps(cLS); out.min = out.final;
                case 'admm'
                    [Kn, lov] = this.pos_matrix(ind, fitting, mu * 1e-3);
                    c = gpuMAPMRI.admm_positivity(M, yg, LR, lw, Kn, lov, gpuMAPMRI.b_mat(ind, fitting.basis), fitting);
                    out.final = toMaps(c); out.min = out.final;
                case {'askadam', 'mcmc'}
                    compress = strcmp(fitting.solver, 'askadam') && fitting.compressData && strcmpi(fitting.lossFunction, 'L2');
                    if compress
                        % exact compression of the L2 objective: ||M c - y||^2 + lambda c'Lc = ||R c - z||^2 + const with
                        % R'R = M'M + lambda L and z = R^-T M'y: Nc data per voxel instead of Nb + Nc (same minimiser)
                        % plus one row carrying the constant ||y||^2 - ||z||^2 (model 0) and row weights (Nc+1)/(Nb+Nc), so
                        % that askadam's loss (mean over rows) equals that of the full data: same steps, same stopping
                        Rc = gpuMAPMRI.sqrt_psd(MtM + lw .* LR);                          % [Nc,Nc,Nv]
                        z  = pagemldivide(pagetranspose(Rc), Mty);                         % [Nc,1,Nv]
                        c0 = max(sum(yg.^2, 1) - sum(z.^2, 1), 0);                          % [1,1,Nv]
                        Nrow = Nc + 1; Yrows = [reshape(gather(z), Nc, Nv); reshape(gather(sqrt(c0)), 1, Nv)];
                        Lh = zeros(1, Nc, Nv, 'like', Rc);                                  % model of the constant row: 0
                    else
                        % regulariser as pseudo-measurements: [M; sqrt(lambda) L^(1/2)] c = [y; 0]
                        Lh = gpuMAPMRI.sqrt_psd(LR) .* sqrt(lw);                          % [Nc,Nc,Nv]
                        Nrow = Nb + Nc; Yrows = [Y; zeros(Nc, Nv)];
                    end
                    dataAug = zeros([dims Nrow], 'single');
                    tmp = zeros(numel(mask), Nrow, 'single'); tmp(iv, :) = single(Yrows.');
                    dataAug(:) = tmp(:);
                    % bounds from the least-squares solution (every coefficient within the box)
                    amp = max(abs(gather(cLS)), [], 2);
                    fitting.lb = [-max(2, 3 * amp); this.lb(Nc+1:end)]; fitting.ub = [max(2, 3 * amp); this.ub(Nc+1:end)];
                    fitting.modelParams = this.modelParams;
                    if isempty(pars0)
                        if ischar(fitting.start) && strcmpi(fitting.start, 'default')
                            pars0 = utils.initialise_x0(dims, this.modelParams, this.startPoint);
                        elseif ischar(fitting.start) && strcmpi(fitting.start, 'admm')
                            [Kn, lov] = this.pos_matrix(ind, fitting, mu * 1e-3);
                            cA = gpuMAPMRI.admm_positivity(M, yg, LR, lw, Kn, lov, gpuMAPMRI.b_mat(ind, fitting.basis), fitting);
                            pars0 = toMaps(cA);
                            if strcmpi(fitting.solver, 'mcmc'); pars0.noise = gpuMAPMRI.to_image(gather(sqrt(mean((reshape(pagemtimes(M, reshape(cA, Nc, 1, Nv)), Nb, Nv) - Y).^2, 1))), iv, dims); end
                            cLS = cA;                                                     % bounds from the start
                        else
                            pars0 = toMaps(cLS);
                            if strcmpi(fitting.solver, 'mcmc'); pars0.noise = gpuMAPMRI.to_image(gather(sqrt(mean((reshape(pagemtimes(M, reshape(cLS, Nc, 1, Nv)), Nb, Nv) - Y).^2, 1))), iv, dims); end
                        end
                    end
                    for k = 1:numel(this.modelParams)
                        if isfield(pars0, this.modelParams{k}); pars0.(this.modelParams{k}) = single(gather(pars0.(this.modelParams{k}))); end
                    end
                    pars0 = mcmc.set_boundary(pars0, fitting.ub, fitting.lb);
                    % opt-in (askadam, compressed L2): whitened coefficients w = R c, so that the data term is ||w - z||^2
                    % (identity design, perfectly conditioned); c = R^-1 w for the positivity penalty and the output
                    % (off with askadam's spatial TV, which must act on the coefficients c, not on w)
                    lam = 0; if isfield(fitting, 'lambda'); lam = fitting.lambda; if iscell(lam); lam = [lam{:}]; end; end
                    whiten = compress && fitting.whiten && ~any(lam(:) > 0); Rinv = [];
                    if whiten
                        C0 = zeros(Nc, Nv);
                        for k = 1:Nc; x = double(pars0.(sprintf('c%d', k))); C0(k, :) = x(iv).'; end
                        W0 = reshape(gather(pagemtimes(Rc, reshape(gpuArray(C0), Nc, 1, Nv))), Nc, Nv);
                        Rinv = single(pagemldivide(Rc, repmat(eye(Nc, 'like', Rc), 1, 1, Nv)));
                        ampw = max([abs(W0), abs(reshape(gather(z), Nc, Nv))], [], 2);
                        fitting.lb(1:Nc) = -(3 * ampw + 1e-3); fitting.ub(1:Nc) = 3 * ampw + 1e-3;
                        for k = 1:Nc; pars0.(sprintf('c%d', k)) = single(gpuMAPMRI.to_image(W0(k, :), iv, dims)); end
                        pars0 = mcmc.set_boundary(pars0, fitting.ub, fitting.lb);
                    end
                    w   = ones(size(dataAug), 'single');
                    if compress; Ms = single(Rc); w = w * ((Nc + 1) / (Nb + Nc)); else; Ms = single(M); end
                    if whiten; Ms = eye(Nc, 'single', 'gpuArray'); end
                    Lhs = single(Lh);
                    if strcmpi(fitting.solver, 'askadam')
                        if fitting.positivity
                            [Kn, lov] = this.pos_matrix(ind, fitting, mu * 1e-3);
                            Kn = single(Kn); lov = single(reshape(lov, 1, []));
                            tvInput = {mask, fitting.lambda, fitting.regmap, fitting.TVmode, fitting.voxelSize};
                            out = askadam().optimisation(dataAug, mask, w, pars0, fitting, {@gpuMAPMRI.fwd_aug, @gpuMAPMRI.reg_positivity}, ...
                                                         {{Ms, Lhs}, {Kn, lov, Nrow, fitting.posWeight, tvInput, Rinv}});
                        else
                            % askadam's own regulariser (spatial TV, fitting.lambda / regmap) remains available
                            out = askadam().optimisation(dataAug, mask, w, pars0, fitting, @gpuMAPMRI.fwd_aug, Ms, Lhs);
                        end
                        if whiten      % back to the coefficients: c = R^-1 w
                            for src = {'final', 'min'}
                                if ~isfield(out, src{1}); continue; end
                                Wf = zeros(Nc, Nv);
                                for k = 1:Nc; x = double(gather(out.(src{1}).(sprintf('c%d', k)))); Wf(k, :) = x(iv).'; end
                                Cf = reshape(gather(pagemtimes(double(Rinv), reshape(gpuArray(Wf), Nc, 1, Nv))), Nc, Nv);
                                for k = 1:Nc; out.(src{1}).(sprintf('c%d', k)) = single(gpuMAPMRI.to_image(Cf(k, :), iv, dims)); end
                            end
                        end
                    else
                        fitting.xStepSize = [0.02 * (fitting.ub(1:Nc) - fitting.lb(1:Nc)) / 6; this.step(Nc+1:end)];
                        out = feval(fitting.mcmcClass).optimisation(dataAug, mask, w, pars0, fitting, @gpuMAPMRI.fwd_aug, Ms, Lhs);
                    end
            end
            out.lambda = gpuMAPMRI.to_image(gather(lw(:)), iv, dims);
        end

        % design matrices M [Nb,Nc,n] and Laplacian matrices LR [Nc,Nc,n] (mu in mm: DIPY's lambda convention)
        function [M, LR] = design(this, ind, fitting, mu, R)
            n = size(mu, 2);
            switch fitting.basis
                case 'anisotropic'
                    M  = this.phi_matrix_batch(ind, fitting.radialOrder, mu, R);
                    [S, T, U] = gpuMAPMRI.STU_matrices(fitting.radialOrder);
                    LR = gpuMAPMRI.laplacian_batch(gpuMAPMRI.laplacian_parts(ind, S, T, U), mu * 1e-3);
                case 'isotropic'
                    M  = gpuMAPMRI.isotropic_M_mu_independent(fitting.radialOrder, this.q .* this.g) .* ...
                         gpuMAPMRI.isotropic_M_mu_dependent(fitting.radialOrder, mu(1, :), this.q);
                    LR = gpuMAPMRI.isotropic_laplacian(ind, 1) .* reshape(gpuArray(double(mu(1, :) * 1e-3)), 1, 1, n);
            end
        end

        % segment data based on slice (extraData maps sliced along z)
        function [dataSeg, maskSeg, extraDataSeg, pars0Seg] = slice_segment(this, data, mask, slice, extraData, pars0) %#ok<INUSL>
            dataSeg = data(:,:,slice,:); maskSeg = mask(:,:,slice); extraDataSeg = struct(); pars0Seg = [];
            if ~isempty(pars0)
                fn = fieldnames(pars0); for k = 1:numel(fn); pars0Seg.(fn{k}) = pars0.(fn{k})(:,:,slice); end
            end
            if ~isempty(extraData)
                fn = fieldnames(extraData);
                for k = 1:numel(fn)
                    if ~ismatrix(extraData.(fn{k})); extraDataSeg.(fn{k}) = extraData.(fn{k})(:,:,slice,:,:,:); else; extraDataSeg.(fn{k}) = extraData.(fn{k}); end
                end
            end
        end

        % normalise by the mean b = 0 signal; exclude NaN/Inf and background voxels
        function [data, mask, signalScale] = prepare_data(this, data, mask)
            [data, mask]    = utils.remove_img_naninf(data, mask);
            isB0            = this.b <= this.b0Threshold;
            if ~any(isB0); error('gpuMAPMRI:noB0', 'MAP-MRI needs b = 0 volumes.'); end
            signalScale     = mean(data(:,:,:,isB0), 4);
            v               = sort(signalScale(mask)); if isempty(v); v = 0; end
            thres           = this.thres_bkg * v(max(1, ceil(0.99*numel(v))));
            mask            = mask & ~(signalScale <= max(thres, 0));
            signalScale     = signalScale .* mask;
            data            = data ./ max(signalScale, eps('single'));
            data(~repmat(mask, [1 1 1 size(data,4)])) = 0;
        end

        % DTI step as DIPY TensorModel 'WLS' (wls_fit_tensor): OLS of log S, then weighted least squares with the
        % weights exp(2 X beta_OLS); the signal is clipped at 1e-4 in the units of the input data (DIPY's
        % MIN_POSITIVE_SIGNAL), i.e. 1e-4 / S0 after the normalisation. Y [Nb,Nv] normalised, S0 [1,Nv] data units.
        % evals [3,Nv] descending, R [3,3,Nv] eigenvectors in columns.
        function [evals, R] = dti_step(this, Y, bmax, S0)
            sel  = this.b <= bmax;
            b = this.b(sel); g = this.g(sel, :); S = Y(sel, :);
            X    = [-b .* [g(:,1).^2, 2*g(:,1).*g(:,2), g(:,2).^2, 2*g(:,1).*g(:,3), 2*g(:,2).*g(:,3), g(:,3).^2], ones(numel(b), 1)];
            L    = log(max(S, 1e-4 ./ max(S0, eps)));
            bOLS = pinv(X) * L;                                                           % [7, Nv]
            w    = exp(X * bOLS);                                                         % [Nb, Nv]
            Nv   = size(S, 2);
            Xg   = gpuArray(X); wg = gpuArray(w); Lg = gpuArray(L);
            A    = pagemtimes(reshape(Xg.', 7, [], 1) .* reshape(wg.^2, 1, [], Nv), Xg);   % X' W^2 X [7,7,Nv]
            r    = pagemtimes(reshape(Xg.', 7, [], 1) .* reshape(wg.^2, 1, [], Nv), reshape(Lg, [], 1, Nv));
            beta = reshape(gather(pagemldivide(A, r)), 7, Nv);                            % Dxx Dxy Dyy Dxz Dyz Dzz logS0
            Dt   = reshape(beta([1 2 4 2 3 5 4 5 6], :), 3, 3, Nv);
            Dt(~isfinite(Dt)) = 0;
            [V, E] = pageeig(Dt);
            e    = real([reshape(E(1,1,:), 1, Nv); reshape(E(2,2,:), 1, Nv); reshape(E(3,3,:), 1, Nv)]);
            [evals, o] = sort(e, 1, 'descend');
            R    = zeros(3, 3, Nv); V = real(V);
            for j = 1:3
                idx = sub2ind([3 Nv], o(j, :), 1:Nv);
                for k = 1:3; Vk = reshape(V(k, :, :), 3, Nv); R(k, j, :) = reshape(Vk(idx), 1, 1, Nv); end
            end
        end

        % anisotropic design matrices for a batch: q-vectors rotated into each voxel's DTI frame
        function M = phi_matrix_batch(this, ind, N, mu, R)
        % mu [3,n], R [3,3,n] -> M [Nb,Nc,n] (double, GPU); E(q) = sum_c c * M
            n  = size(mu, 2); Nb = numel(this.b);
            qv = gpuArray(this.q .* this.g);                                              % [Nb,3]
            Rg = gpuArray(double(R)); mug = gpuArray(double(mu));
            qr = pagemtimes(qv, Rg);                                                      % [Nb,3,n] components in the DTI frame
            P  = cell(1, 3);
            for a = 1:3
                x = 2 * pi * reshape(mug(a, :), 1, 1, n) .* qr(:, a, :);                  % [Nb,1,n]
                P{a} = gpuMAPMRI.hermite_functions(x, N);                                 % [Nb,N+1,n]
            end
            Nc = size(ind, 1);
            M  = zeros(Nb, Nc, n, 'double', 'gpuArray');
            for k = 1:Nc
                s = sum(ind(k, :));
                M(:, k, :) = (-1)^(s/2) .* P{1}(:, ind(k,1)+1, :) .* P{2}(:, ind(k,2)+1, :) .* P{3}(:, ind(k,3)+1, :);
            end
        end

        % positivity constraint P(r) >= -0.1 mm^-3 as Kn c >= lov: the propagator basis on the grid with each row divided
        % by the Gaussian return-to-origin probability kscale = 1/(sqrt(8 pi^3) prod(mu)), lov = -0.1 / kscale [1,1,n].
        % posGridType 'scaled' (default): the grid is fixed in units of each voxel's mu (sqrt(5) mu per axis), so the
        % scaled basis Kn [Ng,Nc] is the same for every voxel (one matrix product per iteration); for the isotropic basis
        % this is DIPY's grid. 'dipy': DIPY's grid of radius sqrt(5) mu_max (an isotropic ball also for the anisotropic
        % basis), Kn [Ng,Nc,n] per voxel
        function [Kn, lov] = pos_matrix(this, ind, fitting, mu_mm)
            n   = size(mu_mm, 2);
            lov = reshape(gpuArray(-0.1 * sqrt(8 * pi^3) * prod(mu_mm, 1)), 1, 1, n);
            if strcmpi(fitting.posGridType, 'dipy')
                Kn = this.psi_batch(ind, fitting, mu_mm) .* (sqrt(8 * pi^3) * reshape(gpuArray(prod(mu_mm, 1)), 1, 1, n));
                return
            end
            unit = gpuMAPMRI.create_rspace(fitting.posGrid, sqrt(5) * fitting.posRadius); % [Ng,3] in units of mu
            Ng = size(unit, 1); Nc = size(ind, 1);
            Kn = zeros(Ng, Nc, 'double', 'gpuArray');
            switch fitting.basis
                case 'anisotropic'
                    % psi = prod_a h_n(r_a/mu_a) / (sqrt(2 pi) mu_a); times sqrt(8 pi^3) prod(mu): prod_a h_n(z_a)
                    P = cell(1, 3);
                    for a = 1:3; P{a} = gpuMAPMRI.hermite_functions(gpuArray(unit(:, a)), fitting.radialOrder); end
                    for k = 1:Nc; Kn(:, k) = P{1}(:, ind(k,1)+1) .* P{2}(:, ind(k,2)+1) .* P{3}(:, ind(k,3)+1); end
                case 'isotropic'
                    % psi = SH (-1)^(j-1) / (sqrt(2) pi u^3) x^(l/2) exp(-x) L(2x), x = r^2/(2u^2); times sqrt(8 pi^3) u^3
                    [r1, th, ph] = gpuMAPMRI.cart2sphere(unit);
                    x = gpuArray(r1.^2 / 2);
                    for k = 1:Nc
                        j = ind(k,1); l = ind(k,2);
                        Kn(:, k) = gpuArray(gpuMAPMRI.real_sh_descoteaux(ind(k,3), ind(k,2), th, ph)) .* ...
                            ((-1)^(j-1) * 2 * sqrt(pi) .* x.^(l/2) .* exp(-x) .* gpuMAPMRI.genlaguerre(j - 1, l + 0.5, 2 * x));
                    end
            end
        end

        % propagator basis on DIPY's adaptive grid (create_rspace(posGrid, sqrt(5) mu_max)) for a batch: mu_mm [3,n] in
        % mm; anisotropic: grid in the DTI frame (DIPY mapmri_psi_matrix); isotropic: mapmri_isotropic_psi_matrix
        function K = psi_batch(this, ind, fitting, mu_mm) %#ok<INUSL>
            n = size(mu_mm, 2); unit = gpuMAPMRI.create_rspace(fitting.posGrid, 1);  % [Ng,3]
            rad = sqrt(5) * max(mu_mm, [], 1);                                           % [1,n]
            Ng = size(unit, 1); Nc = size(ind, 1);
            switch fitting.basis
                case 'anisotropic'
                    P = cell(1, 3);
                    for a = 1:3
                        x = gpuArray(unit(:, a) .* reshape(rad, 1, 1, n));                % [Ng,1,n]
                        z = x ./ reshape(gpuArray(mu_mm(a, :)), 1, 1, n);
                        P{a} = gpuMAPMRI.hermite_functions(z, fitting.radialOrder) ./ (sqrt(2*pi) * reshape(gpuArray(mu_mm(a, :)), 1, 1, n));
                    end
                    K = zeros(Ng, Nc, n, 'double', 'gpuArray');
                    for k = 1:Nc
                        K(:, k, :) = P{1}(:, ind(k,1)+1, :) .* P{2}(:, ind(k,2)+1, :) .* P{3}(:, ind(k,3)+1, :);
                    end
                case 'isotropic'
                    [r1, th, ph] = gpuMAPMRI.cart2sphere(unit);
                    SH = zeros(Ng, Nc);
                    for k = 1:Nc; SH(:, k) = gpuMAPMRI.real_sh_descoteaux(ind(k,3), ind(k,2), th, ph); end
                    u = reshape(gpuArray(mu_mm(1, :)), 1, 1, n); r = gpuArray(r1) .* reshape(gpuArray(rad), 1, 1, n);
                    x = r.^2 ./ (2 * u.^2);
                    K = zeros(Ng, Nc, n, 'double', 'gpuArray');
                    for k = 1:Nc
                        j = ind(k,1); l = ind(k,2);
                        K(:, k, :) = gpuArray(SH(:, k)) .* ((-1)^(j-1) ./ (sqrt(2) * pi * u.^3) .* x.^(l/2) .* exp(-x) .* gpuMAPMRI.genlaguerre(j - 1, l + 0.5, 2 * x));
                    end
            end
        end

    end

    methods (Static)

        % DIPY create_rspace: half-space grid of points within a sphere of radius radius_max, [Ng,3]
        function tab = create_rspace(gridsize, radius_max)
            r = floor(gridsize / 2); [I, J, Kk] = ndgrid(-r:r, -r:r, 0:r);
            v = [I(:) J(:) Kk(:)];
            % DIPY loops i, j over -r..r and k over 0..r with k fastest: same set, same order after sorting below
            [~, o] = sortrows([v(:,1) v(:,2) v(:,3)]); v = v(o, :);
            v = v(sqrt(sum(v.^2, 2)) <= r, :);
            tab = v / r * radius_max;
        end

        % forward model for askadam / mcmc: [M c; L^(1/2) c] per voxel (the second block is the Laplacian regulariser as
        % pseudo-measurements with data 0); pars.c1..cNc [1,Nv] or [1,Nv,Nwalker] -> s [Nb+Nc, Nv(, Nwalker)]
        function s = fwd_aug(pars, M, Lh)
            fn = fieldnames(pars); fn = fn(startsWith(fn, 'c')); Nc = numel(fn);
            C = pars.(sprintf('c%d', 1));
            sz = size(C); Nv = sz(2); Nw = prod(sz(3:end));
            C = reshape(C, 1, 1, Nv, Nw);
            for k = 2:Nc; C = cat(2, C, reshape(pars.(sprintf('c%d', k)), 1, 1, Nv, Nw)); end      % [1,Nc,Nv,Nw]
            s = sum(M .* C, 2);                                                           % [Nrow,1,Nv,Nw]
            if ~isempty(Lh); s = cat(1, s, sum(Lh .* C, 2)); end
            s = reshape(s, size(s, 1), Nv, Nw);
        end

        % askadam positivity penalty: wpos * sum over the grid of max(lov - Kn c, 0)^2 / Ntot, mean over voxels: P(r) < -0.1
        % mm^-3 in units of the voxel's Gaussian return-to-origin probability (see pos_matrix; Ntot = data rows per voxel),
        % plus askadam's spatial TV (fitting.lambda / regmap) if set. Kn [Ng,Nc] shared: one matrix product
        function loss = reg_positivity(pars, Kn, lov, Ntot, wpos, tvInput, Rinv)
            Nc = size(Kn, 2);
            if ismatrix(Kn)
                C = reshape(pars.c1, 1, []);
                for k = 2:Nc; C = cat(1, C, reshape(pars.(sprintf('c%d', k)), 1, [])); end
                if nargin > 6 && ~isempty(Rinv); C = reshape(pagemtimes(Rinv, reshape(C, Nc, 1, [])), Nc, []); end   % whitened: c = R^-1 w
                Kc = Kn * C;                                                                % [Ng,Nv]
            else
                C = reshape(pars.c1, 1, 1, []);
                for k = 2:Nc; C = cat(2, C, reshape(pars.(sprintf('c%d', k)), 1, 1, [])); end
                if nargin > 6 && ~isempty(Rinv); C = reshape(pagemtimes(Rinv, reshape(C, Nc, 1, [])), 1, Nc, []); end
                Kc = reshape(sum(Kn .* C, 2), size(Kn, 1), []);                             % [Ng,Nv]
            end
            viol = max(lov - Kc, 0);
            loss = wpos * mean(sum(viol.^2, 1)) / Ntot;
            if nargin > 5; loss = loss + spatial_total_variation(pars, tvInput{:}); end
        end

        % symmetric square root of positive semi-definite matrices [N,N,n] -> R with R' R = A (batched eig)
        function R = sqrt_psd(A)
            n = size(A, 3);
            isg = isa(A, 'gpuArray'); A = gather((A + pagetranspose(A)) / 2);           % pageeig: CPU only (R2024b)
            [V, D] = pageeig(A);
            N = size(A, 1); D = reshape(real(D), N*N, n);
            d = reshape(sqrt(max(D(1:N+1:end, :), 0)), 1, N, n);                       % eigenvalues [1,N,n]
            R = pagetranspose(real(V) .* reshape(d, 1, N, n));                           % diag(d) V'
            if isg; R = gpuArray(R); end
        end

        % exact positivity: min ||M c - y||^2 + lambda c'Lc  s.t.  K c >= -0.1 (mm^-3) and B'c = 1 (E(0) = 1), as DIPY;
        % batched ADMM (OSQP-type splitting z = A c, l <= z <= u), with the rows of K scaled by the Gaussian
        % return-to-origin probability kscale
        function c = admm_positivity(M, y, LR, lw, Kn, lov, Bm, fitting)
            [~, Nc, n] = size(M); Ng = size(Kn, 1);
            Kn  = cat(1, Kn, repmat(reshape(gpuArray(Bm(:)), 1, Nc), 1, 1, size(Kn, 3)));  % [Ng+1,Nc] shared or [Ng+1,Nc,n]
            lo  = cat(1, reshape(lov, 1, 1, n) .* ones(Ng, 1, n, 'like', Kn), ones(1, 1, n, 'like', Kn));
            hi  = cat(1, inf(Ng, 1, n, 'like', Kn), ones(1, 1, n, 'like', Kn));
            if ~fitting.admmE0; lo(end, :, :) = -inf; hi(end, :, :) = inf; end              % no E(0) = 1 equality
            P   = 2 * (pagemtimes(M, 'transpose', M, 'none') + lw .* LR);
            qv  = 2 * pagemtimes(M, 'transpose', y, 'none');
            rho = fitting.admmRho * reshape(max(abs(reshape(P, Nc*Nc, n)), [], 1), 1, 1, n) / max(1, Nc);
            A   = P + rho .* pagemtimes(Kn, 'transpose', Kn, 'none');
            Ainv = pagemldivide(A, repmat(eye(Nc, 'like', A), 1, 1, n));
            c   = pagemldivide(P, qv);                                                    % unconstrained start
            z   = min(max(pagemtimes(Kn, c), lo), hi); u = zeros(size(z), 'like', z);
            for it = 1:fitting.admmIteration
                c  = pagemtimes(Ainv, qv + rho .* pagemtimes(Kn, 'transpose', z - u, 'none'));
                Kc = pagemtimes(Kn, c);
                z  = min(max(Kc + u, lo), hi);
                u  = u + Kc - z;
            end
            c = reshape(c, Nc, n);
        end

        function fitting2 = check_set_default(fitting)
            if ~isfield(fitting, 'solver'); fitting.solver = 'askadam'; end
            fitting.solver = lower(fitting.solver);
            if ~any(strcmp(fitting.solver, {'askadam', 'mcmc', 'lsq', 'admm'}))
                error('gpuMAPMRI:solver', 'fitting.solver must be ''askadam'', ''mcmc'', ''lsq'' or ''admm''.');
            end
            if strcmp(fitting.solver, 'mcmc')
                fitting2 = mcmc.check_set_default_basic(fitting);
                if ~isfield(fitting, 'mcmcClass'); fitting2.mcmcClass = 'mcmc'; end
                % 50 coefficients updated jointly: plain MH does not move; adaptive step size and covariance by default
                if strcmpi(fitting2.algorithm, 'MH')
                    if ~isfield(fitting, 'adaptStepSize');   fitting2.adaptStepSize = true;   end
                    if ~isfield(fitting, 'adaptCovariance'); fitting2.adaptCovariance = true; end
                end
            else
                % askadam defaults (also the common options of 'lsq' / 'admm', e.g. the memory manager)
                if ~isfield(fitting, 'lossFunction');       fitting.lossFunction = 'L2';            end
                if ~isfield(fitting, 'parameterTransform'); fitting.parameterTransform = 'linear';  end
                if ~isfield(fitting, 'tol');                fitting.tol = 0;                        end
                if ~isfield(fitting, 'convergenceGradTol'); fitting.convergenceGradTol = 0;         end
                fitting2 = askadam.check_set_default_basic(fitting);
                if ~isfield(fitting, 'regmap');     fitting2.regmap = {'c1'};             end   % askadam TV (off: lambda 0)
                if ~iscell(fitting2.regmap);        fitting2.regmap = cellstr(fitting2.regmap); end
                if ~iscell(fitting2.lambda);        fitting2.lambda = num2cell(fitting2.lambda); end
                if ~isfield(fitting, 'compressData'); fitting2.compressData = true;       end
                if strcmp(fitting2.solver, 'askadam') && ~strcmpi(fitting2.lossFunction, 'L2')
                    warning('gpuMAPMRI:lossFunction', 'The Laplacian regulariser is exact for lossFunction ''L2'' only.');
                end
            end
            if ~isfield(fitting, 'positivity');          fitting.positivity = false; fitting2.positivity = false; end
            if ~isfield(fitting, 'start');               fitting2.start = 'prior'; if fitting.positivity; fitting2.start = 'admm'; end; end   % ADMM start: about 5x faster with the positivity penalty
            if ~isfield(fitting, 'radialOrder');         fitting2.radialOrder = 6;               end
            if ~isfield(fitting, 'basis');               fitting2.basis = 'anisotropic';         end
            if ~isfield(fitting, 'laplacianWeight');     fitting2.laplacianWeight = 'gcv';       end
            if ~isfield(fitting, 'dtiBmax');             fitting2.dtiBmax = Inf;                 end
            if ~isfield(fitting, 'eigenvalueThreshold'); fitting2.eigenvalueThreshold = 0.1;     end
            if ~isfield(fitting, 'positivity');          fitting2.positivity = false;            end
            if ~isfield(fitting, 'posGridType');         fitting2.posGridType = 'dipy';          end   % reproduces DIPY
            if ~isfield(fitting, 'whiten');              fitting2.whiten = true;                 end   % askadam: whitened coefficients
            if ~isfield(fitting, 'admmE0');              fitting2.admmE0 = true;                 end   % admm: E(0) = 1 (as DIPY)
            if ~isfield(fitting, 'posRadius');           fitting2.posRadius = 2;                 end   % in sqrt(5) mu ('scaled')
            if ~isfield(fitting, 'posGrid')                                                            % points per axis
                fitting2.posGrid = 15; if strcmpi(fitting2.posGridType, 'scaled'); fitting2.posGrid = 2 * round(7.5 * fitting2.posRadius) + 1; end
            end
            if ~isfield(fitting, 'posWeight');           fitting2.posWeight = 100;               end
            if ~isfield(fitting, 'admmIteration');       fitting2.admmIteration = 1000;          end   % 300: 9% of WM voxels unconverged
            if ~isfield(fitting, 'admmRho');             fitting2.admmRho = 1;                   end
            fitting2.basis = lower(fitting2.basis);
            if ~any(strcmp(fitting2.basis, {'anisotropic', 'isotropic'}))
                error('gpuMAPMRI:basis', 'fitting.basis must be ''anisotropic'' or ''isotropic''.');
            end
            if mod(fitting2.radialOrder, 2) || fitting2.radialOrder < 0 || fitting2.radialOrder > 12
                error('gpuMAPMRI:radialOrder', 'fitting.radialOrder must be even, 0-12.');
            end
            if ischar(fitting2.laplacianWeight)
                if ~strcmpi(fitting2.laplacianWeight, 'gcv'); error('gpuMAPMRI:laplacianWeight', 'fitting.laplacianWeight must be ''gcv'' or a scalar >= 0.'); end
                fitting2.laplacianWeight = 'gcv';
            elseif ~isscalar(fitting2.laplacianWeight) || fitting2.laplacianWeight < 0
                error('gpuMAPMRI:laplacianWeight', 'fitting.laplacianWeight must be ''gcv'' or a scalar >= 0.');
            end
            if fitting2.positivity && ~strcmp(fitting2.solver, 'askadam')
                warning('gpuMAPMRI:positivity', 'fitting.positivity is the askadam penalty; use solver ''admm'' for the exact constraint.');
            end
        end

        % vector over voxels -> image
        function img = to_image(v, iv, dims)
            img = zeros(dims, 'single'); img(iv) = single(v);
        end

        %% index matrices (DIPY mapmri_index_matrix / mapmri_isotropic_index_matrix)
        function ind = index_matrix(N, basis)
            ind = [];
            if nargin < 2 || strcmp(basis, 'anisotropic')
                for n = 0:2:N; for i = 0:n; for j = 0:(n - i); ind(end+1, :) = [n - i - j, j, i]; end; end; end %#ok<AGROW>
            else
                for n = 0:2:N; for j = 1:(1 + n/2); l = n + 2 - 2*j; for m = -l:l; ind(end+1, :) = [j, l, m]; end; end; end %#ok<AGROW>
            end
        end

        % B vector: E(0) = sum_c B_c c (DIPY b_mat / b_mat_isotropic)
        function B = b_mat(ind, basis)
            B = zeros(size(ind, 1), 1);
            if strcmp(basis, 'anisotropic')
                for i = 1:size(ind, 1)
                    n = ind(i, :);
                    if all(mod(n, 2) == 0)
                        B(i) = sqrt(prod(factorial(n))) / prod(arrayfun(@gpuMAPMRI.dfact, n));
                    end
                end
            else
                for i = 1:size(ind, 1)
                    if ind(i, 2) == 0; B(i) = gpuMAPMRI.genlaguerre(ind(i, 1) - 1, 0.5, 0); end
                end
            end
        end

        % double factorial n!! (n >= -1)
        function v = dfact(n)
            v = prod(n:-2:1); if n <= 0; v = 1; end
        end

        % generalised Laguerre polynomial L_n^(a)(x), elementwise in x
        function L = genlaguerre(n, a, x)
            if n < 0; L = zeros(size(x), 'like', x); return; end
            L0 = ones(size(x), 'like', x); if n == 0; L = L0; return; end
            L1 = 1 + a - x; if n == 1; L = L1; return; end
            for k = 1:(n - 1)
                L2 = ((2*k + 1 + a - x) .* L1 - (k + a) .* L0) ./ (k + 1); L0 = L1; L1 = L2;
            end
            L = L1;
        end

        % normalised Hermite functions without the i^-n factor: H_n(x) exp(-x^2/2) / sqrt(2^n n!), n = 0..N
        % (physicists' Hermite polynomials; DIPY mapmri_phi_1d up to the factor i^-n)
        function P = hermite_functions(x, N)
            P  = zeros([size(x, 1), N + 1, size(x, 3)], 'like', x);
            H0 = ones(size(x), 'like', x); H1 = 2 * x;
            e  = exp(-x.^2 / 2);
            P(:, 1, :) = e;
            if N >= 1; P(:, 2, :) = H1 .* e / sqrt(2); end
            for n = 1:(N - 1)
                H2 = 2 * x .* H1 - 2 * n * H0; H0 = H1; H1 = H2;
                P(:, n + 2, :) = H2 .* e / sqrt(2^(n + 1) * factorial(n + 1));
            end
        end

        %% Laplacian regulariser, anisotropic (DIPY map_laplace_s/t/u, mapmri_STU_reg_matrices, mapmri_laplacian_reg_matrix)
        function [S, T, U] = STU_matrices(N)
            d = @(n, m) double(n == m);
            S = zeros(N+1); T = S; U = S;
            for n = 0:N
                for m = 0:N
                    U(n+1, m+1) = (-1)^n * d(n, m) / (2 * sqrt(pi));
                    T(n+1, m+1) = pi^(3/2) * (-1)^(n+1) * (sqrt((m-1)*m) * d(m-2, n) + sqrt((n-1)*n) * d(n-2, m) + (2*n+1) * d(m, n));
                    sqmn = sqrt(gamma(m+1) / gamma(n+1)); sqnm = 1 / sqmn;
                    S(n+1, m+1) = 2 * pi^(7/2) * (-1)^n * (3 * (2*n^2 + 2*n + 1) * d(n, m) + 2 * (2*n + 3) * sqmn * d(m, n+2) + ...
                                  sqmn * d(m, n+4) + 2 * (2*m + 3) * sqnm * d(m+2, n) + sqnm * d(m+4, n));
                end
            end
        end

        % the six mu-independent matrices of the anisotropic Laplacian: LR = ux^3/(uy uz) A1 + uy^3/(ux uz) A2 +
        % uz^3/(ux uy) A3 + 2 ux uy/uz A4 + 2 ux uz/uy A5 + 2 uz uy/ux A6 (pairs with all index differences even)
        function A = laplacian_parts(ind, S, T, U)
            Nc = size(ind, 1); A = zeros(Nc, Nc, 6);
            x = ind(:,1) + 1; y = ind(:,2) + 1; z = ind(:,3) + 1;
            for i = 1:Nc
                for j = 1:Nc
                    if all(mod(ind(i,:) - ind(j,:), 2) == 0)
                        A(i,j,1) = S(x(i),x(j)) * U(y(i),y(j)) * U(z(i),z(j));
                        A(i,j,2) = S(y(i),y(j)) * U(z(i),z(j)) * U(x(i),x(j));
                        A(i,j,3) = S(z(i),z(j)) * U(x(i),x(j)) * U(y(i),y(j));
                        A(i,j,4) = T(x(i),x(j)) * T(y(i),y(j)) * U(z(i),z(j));
                        A(i,j,5) = T(x(i),x(j)) * T(z(i),z(j)) * U(y(i),y(j));
                        A(i,j,6) = T(z(i),z(j)) * T(y(i),y(j)) * U(x(i),x(j));
                    end
                end
            end
        end

        % batched anisotropic Laplacian for mu [3,n] -> [Nc,Nc,n] (single, GPU)
        function LR = laplacian_batch(A, mu)
            n = size(mu, 2); ux = reshape(mu(1,:), 1, 1, n); uy = reshape(mu(2,:), 1, 1, n); uz = reshape(mu(3,:), 1, 1, n);
            f = cat(4, ux.^3 ./ (uy .* uz), uy.^3 ./ (ux .* uz), uz.^3 ./ (ux .* uy), 2 * ux .* uy ./ uz, 2 * ux .* uz ./ uy, 2 * uz .* uy ./ ux);
            Ag = gpuArray(double(A)); fg = gpuArray(double(f));
            LR = zeros(size(A, 1), size(A, 2), n, 'double', 'gpuArray');
            for k = 1:6; LR = LR + Ag(:, :, k) .* fg(:, :, :, k); end
        end

        %% generalised cross-validation, batched (DIPY gcv_cost_function: ||y - S y|| / (N - tr S), S = M (M'M + w L)^-1 M',
        % minimised over w in [1e-5, 10]): log grid, then golden-section refinement in log w
        function w = gcv_batch(M, MtM, Mty, y, LR)
            n = size(M, 3); K = size(M, 1);
            cost = @(lw) gpuMAPMRI.gcv_cost(M, MtM, Mty, y, LR, exp(lw), K);
            grid = linspace(log(1e-5), log(10), 24);
            C = zeros(numel(grid), n, 'like', MtM);
            for k = 1:numel(grid); C(k, :) = cost(grid(k) * ones(1, 1, n, 'like', MtM)); end
            [~, kmin] = min(C, [], 1);
            lo = grid(max(kmin - 1, 1)); hi = grid(min(kmin + 1, numel(grid)));
            lo = reshape(lo, 1, 1, n); hi = reshape(hi, 1, 1, n);
            gr = (sqrt(5) - 1) / 2;
            for it = 1:20
                a  = hi - gr * (hi - lo); bb = lo + gr * (hi - lo);
                fa = reshape(cost(a), 1, 1, n); fb = reshape(cost(bb), 1, 1, n);
                left = fa < fb;
                hi(left) = bb(left); lo(~left) = a(~left);
            end
            w = exp((lo + hi) / 2);
        end

        function c = gcv_cost(M, MtM, Mty, y, LR, w, K)
            w = reshape(w, 1, 1, []);
            A = MtM + w .* LR;
            X = pagemldivide(A, cat(2, Mty, MtM));                                        % [Nc, 1+Nc, n]
            coef = X(:, 1, :); trS = sum(X(:, 2:end, :) .* reshape(eye(size(MtM,1), 'like', MtM), size(MtM,1), size(MtM,1)), [1 2]);
            r = y - pagemtimes(M, coef);
            c = reshape(sqrt(sum(r.^2, 1)) ./ (K - trS), 1, []);
        end

        %% isotropic basis (DIPY mapmri_isotropic_*)
        function u0 = isotropic_scale_factor(mu2)
        % mu2 [3,Nv] = 2 tau lambda; u0 = sqrt(largest real root of -3 u^3 - (X+Y+Z) u^2 + (XY+XZ+YZ) u + 3XYZ)
            Nv = size(mu2, 2); u0 = zeros(1, Nv);
            for v = 1:Nv
                X = mu2(1,v); Y = mu2(2,v); Z = mu2(3,v);
                r = roots([-3, -(X + Y + Z), X*Y + X*Z + Y*Z, 3*X*Y*Z]);
                u0(v) = sqrt(max(real(r)));
            end
        end

        function L = isotropic_laplacian(ind, mu)
            Nc = size(ind, 1); L = zeros(Nc);
            for i = 1:Nc
                for k = i:Nc
                    if ind(i,2) == ind(k,2) && ind(i,3) == ind(k,3)
                        ji = ind(i,1); jk = ind(k,1); l = ind(i,2);
                        if ji == jk + 2
                            v = 2^(2-l) * pi^2 * mu * gamma(5/2 + jk + l) / gamma(jk); L(i,k) = v; L(k,i) = v;
                        elseif ji == jk + 1
                            v = 2^(2-l) * pi^2 * mu * (-3 + 4*ji + 2*l) * gamma(3/2 + jk + l) / gamma(jk); L(i,k) = v; L(k,i) = v;
                        elseif ji == jk
                            L(i,k) = 2^(-l) * pi^2 * mu * (3 + 24*ji^2 + 4*(-2 + l)*l + 12*ji*(-1 + 2*l)) * gamma(1/2 + ji + l) / gamma(ji);
                        elseif ji == jk - 1
                            v = 2^(2-l) * pi^2 * mu * (-3 + 4*jk + 2*l) * gamma(3/2 + ji + l) / gamma(ji); L(i,k) = v; L(k,i) = v;
                        elseif ji == jk - 2
                            v = 2^(2-l) * pi^2 * mu * gamma(5/2 + ji + l) / gamma(ji); L(i,k) = v; L(k,i) = v;
                        end
                    end
                end
            end
            L = gpuArray(L);
        end

        function Q = isotropic_M_mu_independent(N, qvec)
        % qvec [Nb,3] in 1/um -> [Nb,Nc] (GPU single)
            [qval, theta, phi] = gpuMAPMRI.cart2sphere(qvec);
            ind = gpuMAPMRI.index_matrix(N, 'isotropic'); Q = zeros(size(qvec, 1), size(ind, 1));
            for c = 1:size(ind, 1)
                j = ind(c,1); l = ind(c,2); m = ind(c,3); %#ok<NASGU>
                Q(:, c) = sqrt(4*pi) * (-1)^(-l/2) * (2 * pi^2 * qval.^2).^(l/2) .* gpuMAPMRI.real_sh_descoteaux(m, l, theta, phi);
            end
            Q = gpuArray(Q);
        end

        function Q = isotropic_M_mu_dependent(N, mu, qval)
        % mu [1,n], qval [Nb,1] -> [Nb,Nc,n]
            ind = gpuMAPMRI.index_matrix(N, 'isotropic'); n = numel(mu);
            mug = reshape(gpuArray(double(mu)), 1, 1, n); qg = gpuArray(double(qval(:)));
            x = 2 * pi^2 * mug.^2 .* qg.^2;                                               % [Nb,1,n]
            Q = zeros(numel(qval), size(ind, 1), n, 'double', 'gpuArray');
            for c = 1:size(ind, 1)
                j = ind(c,1); l = ind(c,2);
                Q(:, c, :) = mug.^l .* exp(-x) .* gpuMAPMRI.genlaguerre(j - 1, l + 0.5, 2 * x);
            end
        end

        function [r, theta, phi] = cart2sphere(v)
            r = vecnorm(v, 2, 2); theta = acos(min(max(v(:,3) ./ max(r, eps), -1), 1)); theta(r == 0) = 0;
            phi = atan2(v(:,2), v(:,1));
        end

        % real symmetric SH basis of Descoteaux et al. 2007, as DIPY real_sh_descoteaux_from_index (legacy = True):
        % m < 0: sqrt(2) Re(Y_l^|m|); m = 0: Y_l^0; m > 0: sqrt(2) Im(Y_l^m), with Y_l^m the complex SH incl. the
        % Condon-Shortley phase (scipy convention)
        function Y = real_sh_descoteaux(m, l, theta, phi)
            am = abs(m);
            P  = legendre(l, cos(theta(:).'));                                            % [l+1, Nq], includes (-1)^m
            Plm = P(am + 1, :).';
            Nlm = sqrt((2*l + 1) / (4*pi) * factorial(l - am) / factorial(l + am));
            if m < 0;     Y = sqrt(2) * Nlm * Plm .* cos(am * phi(:));
            elseif m == 0; Y = Nlm * Plm;
            else;          Y = sqrt(2) * Nlm * Plm .* sin(am * phi(:));
            end
        end

        %% indices (DIPY MapmriFit.rtop/rtap/rtpp/msd/qiv/ng/ng_parallel/ng_perpendicular)
        function D = indices(coef, mu, ind, Bm, basis, R)
        % coef [Nc,Nv], mu [3,Nv] (mu(1) along the first eigenvector), R [3,3,Nv]
            Nv = size(coef, 2); Bm = Bm(:); sel = Bm > 0;
            switch basis
                case 'anisotropic'
                    s = sum(ind, 2);
                    D.RTOP = (1 ./ (sqrt(8 * pi^3) * prod(mu, 1))) .* sum(((-1).^(s/2)) .* Bm .* coef, 1);
                    D.RTAP = (1 ./ (2 * pi * mu(2,:) .* mu(3,:))) .* sum(((-1).^(sum(ind(sel, 2:3), 2)/2)) .* Bm(sel) .* coef(sel, :), 1);
                    D.RTPP = (1 ./ (sqrt(2 * pi) * mu(1,:))) .* sum(((-1).^(ind(sel, 1)/2)) .* Bm(sel) .* coef(sel, :), 1);
                    nx = ind(sel,1); ny = ind(sel,2); nz = ind(sel,3); ss = nx + ny + nz;
                    den = sqrt(2.^(-ss) .* factorial(nx) .* factorial(ny) .* factorial(nz)) .* gamma(0.5 - 0.5*nx) .* gamma(0.5 - 0.5*ny) .* gamma(0.5 - 0.5*nz);
                    num = ((-1).^(-0.5*ss)) .* pi^(3/2) .* ((1 + 2*nx) .* mu(1,:).^2 + (1 + 2*ny) .* mu(2,:).^2 + (1 + 2*nz) .* mu(3,:).^2);
                    D.MSD = sum(coef(sel, :) .* (num ./ den), 1);
                    ux = mu(1,:); uy = mu(2,:); uz = mu(3,:);
                    numq = 8 * pi^2 * (ux .* uy .* uz).^3 .* (sqrt(factorial(nx) .* factorial(ny) .* factorial(nz)) .* gamma(0.5 - 0.5*nx) .* gamma(0.5 - 0.5*ny) .* gamma(0.5 - 0.5*nz));
                    denq = sqrt(2.^(-1 + nx + ny + nz)) .* ((1 + 2*nx) .* uy.^2 .* uz.^2 + ux.^2 .* ((1 + 2*nz) .* uy.^2 + (1 + 2*ny) .* uz.^2));
                    D.QIV = sum(coef(sel, :) .* (numq ./ denq), 1);
                    D.NG = sqrt(max(1 - coef(1, :).^2 ./ sum(coef.^2, 1), 0));
                    % parallel / perpendicular non-Gaussianity
                    apar = zeros(size(coef)); a0 = apar; aperp = apar; a00 = apar;
                    for i = 1:size(ind, 1)
                        n1 = ind(i,1); n2 = ind(i,2); n3 = ind(i,3);
                        if mod(n2, 2) + mod(n3, 2) == 0
                            apar(i, :) = coef(i, :) * (-1)^((n2 + n3)/2) * sqrt(factorial(n2) * factorial(n3)) / (gpuMAPMRI.dfact(n2) * gpuMAPMRI.dfact(n3));
                            if n1 == 0; a0(i, :) = apar(i, :); end
                        end
                        if mod(n1, 2) == 0 && mod(n2, 2) == 0 && mod(n3, 2) == 0
                            aperp(i, :) = coef(i, :) * (-1)^(n1/2) * sqrt(factorial(n1)) / gpuMAPMRI.dfact(n1);
                            if n2 == 0 && n3 == 0; a00(i, :) = aperp(i, :); end
                        end
                    end
                    D.NGpar  = sqrt(max(1 - sum(a0.^2, 1) ./ sum(apar.^2, 1), 0));
                    D.NGperp = sqrt(max(1 - sum(a00.^2, 1) ./ sum(aperp.^2, 1), 0));
                case 'isotropic'
                    u0 = mu(1, :); j = ind(:, 1);
                    D.RTOP = (1 ./ u0.^3) .* sum((1 / (2 * sqrt(2) * pi^(3/2))) * ((-1).^(j - 1)) .* Bm .* coef, 1);
                    D.MSD  = u0.^2 .* sum(((4 * j(sel) - 1) .* Bm(sel)) .* coef(sel, :), 1);
                    D.QIV  = u0.^5 .* sum((8 * (-1).^(1 - j(sel)) * sqrt(2) * pi^(7/2) ./ ((4 * j(sel) - 1) .* Bm(sel))) .* coef(sel, :), 1);
                    % RTAP / RTPP along the first DTI eigenvector (DIPY isotropic forms)
                    [rtapv, rtppv] = gpuMAPMRI.isotropic_rtap_rtpp_vectors(ind);
                    dirs = reshape(R(:, 1, :), 3, Nv).';
                    [~, th, ph] = gpuMAPMRI.cart2sphere(dirs);
                    SH = zeros(size(ind, 1), Nv);
                    for c = 1:size(ind, 1); SH(c, :) = gpuMAPMRI.real_sh_descoteaux(ind(c,3), ind(c,2), th, ph).'; end
                    D.RTAP = (1 ./ u0.^2) .* sum(coef .* rtapv .* SH, 1);
                    D.RTPP = (1 ./ u0) .* sum(coef .* rtppv .* SH, 1);
            end
        end

        function [rtapv, rtppv] = isotropic_rtap_rtpp_vectors(ind)
            N = max(ind(:,1) * 2 + ind(:,2) - 2); rtapv = zeros(size(ind, 1), 1); rtppv = rtapv; count = 0;
            bf = @(n, k) gamma(n + 1) / (gamma(n - k + 1) * gamma(k + 1));
            for n = 0:2:N
                for j = 1:(1 + n/2)
                    l = n + 2 - 2*j;
                    kappa = (-1)^(j - 1) * 2^(-(l + 3)/2) / pi; ms = 0; mp = 0;
                    for k = 0:(j - 1)
                        ms = ms + (-1)^k * bf(j + l - 0.5, j - k - 1) * gamma((l + 1)/2 + k) / (factorial(k) * 0.5^((l + 1)/2 + k));
                        mp = mp + (-1)^k * bf(j + l - 0.5, j - k - 1) * gamma(l/2 + k + 1/2) / (factorial(k) * 0.5^(l/2 + 1/2 + k));
                    end
                    for m = -l:l
                        count = count + 1;
                        rtapv(count) = 2 * kappa * ms;
                        rtppv(count) = (-1/2)^(l/2) / sqrt(pi) * mp;
                    end
                end
            end
        end

    end
end
