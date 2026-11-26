classdef utils < handle
% Kwok-Shing Chan @ MGH
% kchan2@mgh.harvard.edu
% 
% This is the class of all askadam realted functions
%
% Date created: 25 September 2024 
% Date modified: 
%

    properties (Constant)
        epsilon = 1e-8;
    end

    properties (GetAccess = public, SetAccess = protected)

    end

    methods

    end

    methods(Static)

        % S0 back in data units for classes that fit data normalised by a per-voxel signalScale [x,y,z]: S0 of every
        % point estimate (askadam: final, min; mcmc: the metrics in fitting.metric) is multiplied by signalScale, and
        % the mcmc posterior samples ([Nvoxel, Nsample, Nrep], masked voxels) by signalScale(mask). Sets
        % out.S0Units = 'data'. Estimates without S0 (e.g. mcmc_bayes with S0Param marginalised) are left unchanged.
        function out = rescale_S0(out, signalScale, mask, fitting)
            switch fitting.solver
                case 'askadam'; src = {'final', 'min'};
                case 'mcmc';    src = [cellstr(fitting.metric), {'posterior'}];
                otherwise;      src = {};
            end
            for ks = 1:numel(src)
                if isfield(out, src{ks}) && isstruct(out.(src{ks})) && isfield(out.(src{ks}), 'S0')
                    S0 = out.(src{ks}).S0;
                    if isequal(size(S0, 1:3), size(mask, 1:3))
                        out.(src{ks}).S0 = S0 .* signalScale;                         % maps [x,y,z]
                    elseif size(S0, 1) == nnz(mask)
                        out.(src{ks}).S0 = S0 .* signalScale(mask(:) > 0);            % posterior [Nvoxel, Nsample, Nrep]
                    else
                        warning('utils:rescaleS0', 'out.%s.S0 left relative to the normalisation (unexpected size).', src{ks});
                    end
                end
            end
            out.S0Units = 'data';
        end

        function v = GACELLE_version()
        % Return (and print) the installed GACELLE toolbox version.
        %
        %   v = utils.GACELLE_version();
            v = 'v1.1';
            fprintf('GACELLE version: %s\n', v);
        end

        function s = struct2gpusingle(s)
        % Recursively convert all numeric arrays in a struct to gpuArray single.
            fn = fieldnames(s);
            for k = 1:numel(s)
                for i = 1:numel(fn)
                    v = s(k).(fn{i});
                    if isnumeric(v) && ~issparse(v) && ~isa(v, 'gpuArray')
                        s(k).(fn{i}) = gpuArray(single(v));
                    elseif isstruct(v)
                        s(k).(fn{i}) = utils.struct2gpusingle(v);
                    elseif iscell(v)
                        s(k).(fn{i}) = utils.cell2gpusingle(v);
                    end
                end
            end
        end
        
        function c = cell2gpusingle(c)
            for i = 1:numel(c)
                v = c{i};
                if isnumeric(v) && ~issparse(v) && ~isa(v, 'gpuArray')
                    c{i} = gpuArray(single(v));
                elseif isstruct(v)
                    c{i} = utils.struct2gpusingle(v);
                elseif iscell(v)
                    c{i} = utils.cell2gpusingle(v);
                end
            end
        end

        function s = struct2single(s)
        % Recursively convert all numeric arrays in a struct to single precision.
            fn = fieldnames(s);
            for k = 1:numel(s)            % handle struct arrays
                for i = 1:numel(fn)
                    v = s(k).(fn{i});
                    if isnumeric(v)
                        s(k).(fn{i}) = single(v);
                    elseif isstruct(v)
                        s(k).(fn{i}) = utils.struct2single(v);
                    elseif iscell(v)
                        s(k).(fn{i}) = utils.cell2single(v);
                    end
                end
            end
        end
        
        function c = cell2single(c)
            for i = 1:numel(c)
                v = c{i};
                if isnumeric(v)
                    c{i} = single(v);
                elseif isstruct(v)
                    c{i} = utils.struct2single(v);
                elseif iscell(v)
                    c{i} = utils.cell2single(v);
                end
            end
        end

        function data = vectorise(data)
            data = data(:);
        end

        function [data_masked] = masking_ND2GD_preserve(data,mask)
        % this function concatenate the first 3 dimension of data and stored in the second dim, while preserving the 4th onward dim
        % data: [x,y,z,a,b,c] -> data_masked: [1,x*y*z,1,a,b,c]
            dims            = size(data,1:3);
            dims_nonspatial = size(data,4:ndims(data));

            if nargin < 2 || isempty(mask)
                mask = ones(dims);
            end

            % get mask index
            if numel(mask) == prod(dims)
                mask_idx    = find(mask>0);
            else
                mask_idx = mask;
            end
            
            data            = reshape(data,[1,prod(dims),1,dims_nonspatial]);
            data_masked     = data(1,mask_idx,1,:,:,:,:,:,:,:,:,:,:);

        end

        function data_struct = masking_ND2GD_preserve_struct(data_struct,mask)
            % get fields
            fieldname = fieldnames(data_struct); 

            % loop all fields
            for km = 1:numel(fieldname)
                dims = size(data_struct.(fieldname{km}),1:3);
                if all(dims == size(mask,1:3))
                    data_struct.(fieldname{km}) = utils.masking_ND2GD_preserve(data_struct.(fieldname{km}),mask); 
                end
            end

        end

        function [data] = undo_masking_ND2GD_preserve(data_masked,mask)

            dims            = size(mask,1:3);
            dims_nonspatial = size(data_masked,4:ndims(data_masked));

            if isempty(dims_nonspatial)
                data = utils.reshape_GD2ND(data_masked,mask);
            else

                mask_idx = find(mask>0);

                data             = zeros([prod(dims) dims_nonspatial], 'like', data_masked);
                data(mask_idx,:) = data_masked;
                data = reshape(data,[dims dims_nonspatial]);
                
            end

        end

        function data_struct = undo_masking_ND2GD_preserve_struct(data_struct,mask)
            % get fields
            fieldname = fieldnames(data_struct); 

            % loop all fields
            for km = 1:numel(fieldname)
                if ~isscalar(data_struct.(fieldname{km})) && ~isscalar(mask)
                    data_struct.(fieldname{km}) = utils.undo_masking_ND2GD_preserve(data_struct.(fieldname{km}),mask); 
                end
            end
        end

        % this function reshape ND data into GACELLE 2D (i.e.GD) input specific for this package, ie..[Nmeas,Nvoxel]
        function [data, mask_idx] = reshape_ND2GD(data,mask)

            [data, mask_idx] = utils.vectorise_NDto2D(data,mask);

            data = data.';

        end

        % this function reshape ND data stored in a structure array into askAdam 2D (i.e.AD) input specific for this package, ie..[Nmeas,Nvoxel]
        function data_struct = reshape_ND2GD_struct(data_struct,mask)

            % get fields
            fieldname = fieldnames(data_struct); 
            
            % loop all fields
            for km = 1:numel(fieldname)
                if ~isscalar(data_struct.(fieldname{km}))
                    data_struct.(fieldname{km}) = utils.reshape_ND2GD(data_struct.(fieldname{km}),mask); 
                end
            end

        end

        % this function reshape ND data stored in a structure array into askAdam 2D (i.e.AD) input specific for this package, ie..[Nmeas,Nvoxel]
        function data_struct = gpu_reshape_ND2GD_struct(data_struct,mask)

            % get fields
            fieldname = fieldnames(data_struct); 
            
            % loop all fields
            for km = 1:numel(fieldname)
                data_struct.(fieldname{km}) = gpuArray(single( utils.reshape_ND2GD(data_struct.(fieldname{km}),mask) )); 
            end

        end

        % undo reshape_ND2GD
        function data = reshape_GD2ND(data,mask)

            data = utils.reshape_ND2image(data.',mask);

        end

        % undo reshape_ND2GD_struct
        function data_struct = reshape_GD2ND_struct(data_struct,mask)

            % get fields
            fieldname = fieldnames(data_struct);

            % loop all fields
            for km = 1:numel(fieldname)
                data_struct.(fieldname{km}) = utils.reshape_GD2ND(data_struct.(fieldname{km}),mask); 
            end
            

        end

        % reshape N-D image to 2D with the 1st dimension=spataial dimension and 2nd dimension=combine from 4th and onwards 
        function [data, mask_idx] = vectorise_NDto2D(data,mask)
        % mask can be (1-3)D or 1-D index 

            dims = size(data,[1 2 3]);

            if nargin < 2 || isempty(mask)
                mask = ones(dims);
            end

             % vectorise data
            data        = reshape(data,prod(dims),prod(size(data,4:ndims(data))));
            % get mask index
            if numel(mask) == prod(dims)
                mask_idx    = find(mask>0);
            else
                mask_idx = mask;
            end
            data        = data(mask_idx,:);

            if ~isreal(data)
                data = cat(2,real(data),imag(data));
            end

        end

        function [dataND] = vectorise_2DtoND(data2D,mask)
            dims = size(mask,1:3);

            mask_idx = find(mask>0);

            dataND = zeros(numel(mask),size(data2D,2));
            dataND(mask_idx,:) = data2D;

            dataND = reshape(dataND,[dims size(data2D,2)]);

        end

        % vectorise N-D image to 2D with the 1st dimension=spataial dimension and 2nd dimension=combine from 4th and onwards 
        function [data, mask_idx] = gpu_vectorise_NDto2D(data,mask)

            [data, mask_idx] = utils.vectorise_NDto2D(data,mask);

            % put data onto gpu
            data = gpuArray( single( data ));

        end

        % apply vectorise_NDto2D on all fields in the input structure
        function [data_struct] = vectorise_NDto2D_struct(data_struct,mask)

            % get fields
            fieldname = fieldnames(data_struct); 
            
            % loop all fields
            for km = 1:numel(fieldname)
                data_struct.(fieldname{km}) = utils.vectorise_NDto2D(data_struct.(fieldname{km}),mask); 
            end

        end

        % apply vectorise_NDto2D on all fields in the input structure
        function [data_struct] = gpu_vectorise_NDto2D_struct(data_struct,mask)

            % get fields
            fieldname = fieldnames(data_struct); 
            
            % loop all fields
            for km = 1:numel(fieldname)
                data_struct.(fieldname{km}) = utils.gpu_vectorise_NDto2D(data_struct.(fieldname{km}),mask); 
            end

        end

        % bring dlarray variable to cpu
        function data = dlarray2single(data)
            if isdlarray(data)
                data = extractdata(data);
            end
            if isgpuarray(data)
                data = gather(data);
            end
        end

        % this utility function to convert the MCMC posterior distribution into 4D/5D image
        function img = reshape_ND2image(dist,mask)
            
            if ~isscalar(dist)
                imageDims = size(mask,1:3);
                extraDims = size(dist,2:ndims(dist));
    
                % find masked signal
                mask_idx            = find(mask>0);
                % reshape the input to an image         
                img                     = zeros(numel(mask),extraDims,'like',dist); 
                img(mask_idx,:,:,:,:,:) = dist; 
                img                     = reshape(img, [imageDims, extraDims]);
            else
                img = dist;
            end
            
        end

        function data_struct = reshape_2DinputtoND_struct(data_struct,mask)

            % get fields
            fieldname = fieldnames(data_struct);

            % loop all fields
            for km = 1:numel(fieldname)
                data_struct.(fieldname{km}) = utils.reshape_ND2image(data_struct.(fieldname{km}).',mask); 
            end

        end

        %  % this utility function to convert the MCMC posterior distribution into 4D/5D image
        % function data_struct = reshape_ND2image_struct(data_struct,mask)
        % 
        %     % get fields
        %     fieldname = fieldnames(data_struct); 
        % 
        %     % loop all fields
        %     for km = 1:numel(fieldname)
        %         data_struct.(fieldname{km}) = utils.reshape_ND2image(data_struct.(fieldname{km}),mask); 
        %     end
        % 
        % end
        
        % make sure input vector is a row vector
        function vector = row_vector(vector)
            vector = reshape(vector, 1, []); 
        end

        function E = rician_mean_smooth(nu, sigma)
        % E[|nu + sigma (n1 + i n2)|] = sigma sqrt(pi/2) L_{1/2}(-nu^2/(2 sigma^2)), elementwise, with only elementwise
        % operations so that dlarray (askadam) can differentiate it; exponentially scaled Bessel functions I0, I1 by the
        % polynomial approximations of Abramowitz & Stegun 9.8.1-9.8.4 (relative error ~1e-7). nu and sigma broadcast.
            sigma = max(sigma, 1e-8);
            t     = nu.^2 ./ (4 * sigma.^2);
            lo    = t <= 3.75;
            tl    = min(t, 3.75); y = (tl / 3.75).^2;                                % small argument (scaled by exp(-t))
            i0l   = (1 + y.*(3.5156229 + y.*(3.0899424 + y.*(1.2067492 + y.*(0.2659732 + y.*(0.0360768 + y.*0.0045813)))))) .* exp(-tl);
            i1l   = tl .* (0.5 + y.*(0.87890594 + y.*(0.51498869 + y.*(0.15084934 + y.*(0.02658733 + y.*(0.00301532 + y.*0.00032411)))))) .* exp(-tl);
            th    = max(t, 3.75); z = 3.75 ./ th;                                     % large argument
            i0h   = (0.39894228 + z.*(0.01328592 + z.*(0.00225319 + z.*(-0.00157565 + z.*(0.00916281 + z.*(-0.02057706 + z.*(0.02635537 + z.*(-0.01647633 + z.*0.00392377)))))))) ./ sqrt(th);
            i1h   = (0.39894228 + z.*(-0.03988024 + z.*(-0.00362018 + z.*(0.00163801 + z.*(-0.01031555 + z.*(0.02282967 + z.*(-0.02895312 + z.*(0.01787654 + z.*-0.00420059)))))))) ./ sqrt(th);
            i0e   = lo .* i0l + (1 - lo) .* i0h;
            i1e   = lo .* i1l + (1 - lo) .* i1h;
            E     = sqrt(pi/2) * sigma .* ((1 + 2*t) .* i0e + 2*t .* i1e);
        end

        function [data, mask] = set_nan_inf_zero(data)
            mask = or(isnan(data), isinf(data));
            data(mask)  = 0;
        end
        
        % make sure data does not contain any NaN/Inf and update mask
        function [data,mask] = remove_img_naninf(data,mask)
        % Input
        % -------
        % data  : N-D image that may or may not contains NaN or Inf
        % mask  : 2D/3D mask
        %
        % Output
        % -------
        % data  : N-D image that is free from NaN or Inf
        % mask  : 2/3D mask that excludes NaN or Inf voxels
        %
            % mask sure no nan or inf
            Nvoxel_old              = numel(mask(mask>0));
            [data, masknaninf]      = utils.set_nan_inf_zero(data);
            mask_nonnaninf          = ~masknaninf;
            % mask_nonnaninf          = and(~isnan(data) , ~isinf(data));
            % data(mask_nonnaninf==0)  = 0;
            for k = 4:ndims(data)
                mask_nonnaninf          = min(mask_nonnaninf,[],k);
            end
            mask                    = and(mask,mask_nonnaninf);
            Nvoxel_new              = numel(mask(mask>0));
            if Nvoxel_old ~= Nvoxel_new
                disp('The mask is updated due to the presence of NaN/Inf. Please make use of the output mask in your subseqeunt analysis.');
            end
        end

        %%%%%% Memory management

        function [nvidiaPID, logFile, matlabPID] = start_probe_logging()
            matlabPID = feature('getpid');
            logFile   = strcat(tempname, '_gacelle_probe.csv');
            
            % Log total GPU memory AND per-process breakdown
            % Two columns: total_used, matlab_process_used
            % We poll total (high time resolution) and correct for non-MATLAB usage
            % "timeout 60" bounds the process lifetime independently of whether
            % the caller ever reaches a cleanup call (e.g. on a hard crash).
            cmd = sprintf(['timeout 60 nvidia-smi --query-gpu=memory.used ' ...
                           '--format=csv,noheader,nounits -lms 5 > %s &'], logFile);
            system(cmd);
            % Match by logFile (unique via tempname), not by process name -
            % "pgrep -n nvidia-smi" grabs the most recently started
            % nvidia-smi system-wide, which can be a stale/orphaned process
            % from a previous interrupted session rather than this one.
            [~, pidStr] = system(sprintf('pgrep -f "%s"', logFile));
            nvidiaPID   = strtrim(pidStr);
        end
        
        function otherMem_MB = get_other_process_memory(matlabPID)
        % Query memory used by all GPU processes EXCEPT MATLAB.
        % This is used to correct the total-GPU readings.
            [status, cmdout] = system('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits');
            if status ~= 0 || isempty(strtrim(cmdout))
                otherMem_MB = 0;
                return
            end
            
            lines       = strtrim(splitlines(strtrim(cmdout)));
            otherMem_MB = 0;
            for k = 1:numel(lines)
                if isempty(lines{k}); continue; end
                parts = strsplit(lines{k}, ',');
                if numel(parts) < 2; continue; end
                pid = str2double(strtrim(parts{1}));
                mem = str2double(strtrim(parts{2}));
                if pid ~= matlabPID && ~isnan(mem)
                    otherMem_MB = otherMem_MB + mem;
                end
            end
        end

        function absolutePeak_MiB = read_absolute_peak_from_log(logFile)
        % Return the absolute maximum GPU memory used during the probe window,
        % after discarding early startup samples.
        % Caller is responsible for subtracting other-process memory.
        
            try
                attempts = 0;
                while ~isfile(logFile) && attempts < 20
                    pause(0.05); attempts = attempts + 1;
                end
        
                T    = readtable(logFile, 'FileType','text', 'Delimiter',',', ...
                                 'VariableNamingRule','preserve');
                vals = T{:,1};
                if ~isnumeric(vals)
                    vals = str2double(erase(string(vals), ' MiB'));
                end
                vals = vals(~isnan(vals));
        
                if numel(vals) < 5
                    warning('GACELLE:memoryLog', 'Too few samples (%d) in %s', numel(vals), logFile);
                    absolutePeak_MiB = max(vals);
                    return
                end
        
                % Discard first 5% - nvidia-smi startup + fit initialisation noise
                nDiscard         = max(2, round(0.05 * numel(vals)));
                vals             = vals(nDiscard+1:end);
                absolutePeak_MiB = max(vals);
        
                fprintf('    [mem log] samples=%d, discarded=%d, peak=%.0f MiB\n', ...
                    numel(vals)+nDiscard, nDiscard, absolutePeak_MiB);
        
            catch ME
                warning('GACELLE:memoryLog', 'Could not read %s: %s', logFile, ME.message);
                g                = gpuDevice;
                absolutePeak_MiB = (g.TotalMemory - g.FreeMemory) / 1024^2;
            end
        end

        % Add get_available_vram to utils.m
        function memAvail_MiB = get_available_vram(gpuIndex)
            if nargin < 1; gpuIndex = 0; end
            [status, cmdout] = system(sprintf(...
                'nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits --id=%d', gpuIndex));
            if status == 0
                lines        = strtrim(splitlines(strtrim(cmdout)));
                memAvail_MiB  = str2double(lines{1});
            else
                warning('GACELLE:memoryQuery', ...
                    'nvidia-smi unavailable; falling back to gpu.AvailableMemory. May be inaccurate on shared HPC nodes.');
                g            = gpuDevice;
                memAvail_MiB  = g.AvailableMemory / 1024^2;
            end
        end

        function kill_and_cleanup(pid, logFile)
        % utils.kill_and_cleanup  Best-effort termination of a probe/profile's
        % background nvidia-smi process and removal of its log file.
        %
        % Designed to be safe to call unconditionally - on every code path
        % (success, OOM-catch, any-other-error-catch) - even if pid is empty,
        % already dead, or invalid, or logFile does not exist. This is the
        % single point of cleanup used by both find_optimal_segment_3D and
        % run_and_profile, so any future fix to orphan-handling only needs to
        % be made once.
        %
        % Input
        %   pid     : string, PID of the nvidia-smi process to terminate, as
        %             captured via "pgrep -f <logFile>" (NOT "pgrep -n
        %             nvidia-smi", which matches by process name and can
        %             grab an unrelated/stale process system-wide). May be
        %             empty if pgrep failed to find a match.
        %   logFile : string, full path to the probe/profile's nvidia-smi
        %             log CSV file. Deleted if present.
        %
        % See also: utils.find_optimal_segment_3D, utils.run_and_profile,
        %           utils.cleanup_orphaned_probes
        
            if nargin < 2; logFile = ''; end
        
            if ~isempty(pid)
                % Graceful termination first, then a brief wait for any
                % in-flight write to flush before the file is deleted.
                system(sprintf('kill %s 2>/dev/null', pid));
                pause(0.1);
                % Escalate to SIGKILL in case the process was mid-write,
                % ignored SIGTERM, or is otherwise still alive. Safe to call
                % even if the process already died from the first kill -
                % system() on a missing PID is a silent no-op, not an error.
                system(sprintf('kill -9 %s 2>/dev/null', pid));
                pause(0.05);
            end
        
            if ~isempty(logFile) && isfile(logFile)
                try
                    delete(logFile);
                catch ME
                    warning('GACELLE:cleanupFailed', ...
                        'Could not delete log file %s: %s', logFile, ME.message);
                end
            end
        end

        function cleanup_orphaned_probes()
        % utils.cleanup_orphaned_probes  Kill any leftover nvidia-smi
        % processes writing to GACELLE probe/profile logfiles, and delete
        % any stale logfiles sitting in tempdir.
        %
        % This handles debris left behind by a PREVIOUS session that was
        % interrupted (crash, Ctrl-C, killed kernel) before its own
        % kill_and_cleanup call could run - e.g. a probe's nvidia-smi
        % process that was orphaned and has been polling/appending to its
        % CSV log ever since, sometimes growing to a very large file.
        %
        % Safe to call at any time, including when no GACELLE probe is
        % currently running: it only targets processes/files matching the
        % "_gacelle_probe.csv" / "_gacelle_profile.csv" naming pattern used
        % exclusively by find_optimal_segment_3D and run_and_profile, so it
        % will not affect unrelated nvidia-smi usage on a shared machine.
        %
        % Recommended: call this once at the start of a session, e.g. in a
        % startup script, or any time you suspect a previous run was
        % interrupted mid-probe.
        %
        % See also: utils.kill_and_cleanup, utils.find_optimal_segment_3D,
        %           utils.run_and_profile
        
            patterns = {'_gacelle_probe.csv', '_gacelle_profile.csv'};
        
            nKilled = 0;
            nDeleted = 0;
        
            for kpat = 1:numel(patterns)
                pat = patterns{kpat};
        
                % Kill any nvidia-smi process whose command line references a
                % logfile matching this pattern, wherever it lives in tempdir.
                [~, pidList] = system(sprintf('pgrep -f "%s"', pat));
                pids = strsplit(strtrim(pidList));
                for kpid = 1:numel(pids)
                    if ~isempty(pids{kpid})
                        system(sprintf('kill -9 %s 2>/dev/null', pids{kpid}));
                        nKilled = nKilled + 1;
                    end
                end
        
                % Delete any stale logfiles matching this pattern in tempdir.
                staleFiles = dir(fullfile(tempdir, ['*' pat]));
                for kf = 1:numel(staleFiles)
                    f = fullfile(staleFiles(kf).folder, staleFiles(kf).name);
                    try
                        delete(f);
                        nDeleted = nDeleted + 1;
                    catch ME
                        warning('GACELLE:cleanupFailed', ...
                            'Could not delete stale log file %s: %s', f, ME.message);
                    end
                end
            end
        
            if nKilled > 0 || nDeleted > 0
                fprintf('utils.cleanup_orphaned_probes: terminated %d orphaned process(es), deleted %d stale log file(s).\n', ...
                    nKilled, nDeleted);
            end
        end

        function [seg,NSegment] = find_optimal_segment_3D(modelObj, data, mask, fitting, varargin)
        % modelObj : the model object (e.g. gpuMCRMWI, gpuJointR1R2starMapping)
        %            must implement: fit_probe, slice_segment, fit_segment, postprocess_segments
        %
        % fitting.segmentOverlap (default 0)  : number of halo slices added on each
        %                                        *internal* segment boundary, to give
        %                                        3D-coupled regularisers (e.g. 3D TV)
        %                                        correct neighbour information across
        %                                        segment cuts. Has no effect when
        %                                        NSegment == 1. Default 0 reproduces
        %                                        legacy (no-halo) behaviour exactly.
        % fitting.NSegmentUser (default [])   : user-requested minimum segment count.
        %                                        Treated as a FLOOR, not an override:
        %                                        NSegment = max(NSegmentUser, memoryRequired).
        %                                        This guarantees the memory logic can
        %                                        only ever add segments, never remove
        %                                        the safety margin it computed, so this
        %                                        option cannot by itself cause an OOM.
        %
        % Output
        % seg : struct array, one entry per segment, with fields:
        %         .owned  - global slice indices this segment is responsible for
        %                   (used to write results back; disjoint across segments,
        %                   and exactly partitions 1:size(mask,3))
        %         .fit    - global slice indices actually extracted/fitted, i.e.
        %                   .owned padded with up to fitting.segmentOverlap halo
        %                   slices on internal faces only (never past the true
        %                   volume boundary)
        %         .local  - position of .owned within .fit (i.e. .owned - .fit(1) + 1),
        %                   precomputed here so callers never re-derive this arithmetic
        %       When NSegment == 1, seg(1).owned == seg(1).fit == 1:size(mask,3) and
        %       seg(1).local == seg(1).owned, identical to today's single-segment case.

        % if nargin < 4; safetyFactor = 1; end
            safetyFactor = 1;

            % --- new opt-in options, both default to legacy behaviour ---
            if ~isfield(fitting,'segmentOverlap') || isempty(fitting.segmentOverlap)
                fitting.segmentOverlap = 0;
            end
            if ~isfield(fitting,'NSegmentUser')
                fitting.NSegmentUser = [];
            end
            h            = fitting.segmentOverlap;
            NSegmentUser = fitting.NSegmentUser;
            if isempty(NSegmentUser) || NSegmentUser < 1
                NSegmentUser = 1;
            else
                NSegmentUser = round(NSegmentUser);
            end

            gpu = gpuDevice; reset(gpu);

            Nvoxel      = nnz(mask);
            probeMin    = 100;
            probeMax    = min(round(Nvoxel*0.1),1e5);
            probeSize   = [probeMin probeMax];
            if probeMax <= probeMin
                fitting.autoMemManage = 0;  % size too small
            end

            % NOTE: the NSegmentUser floor is honoured even when autoMemManage is
            % off or skipped (small data) below - a user asking for N segments for
            % a non-memory reason (e.g. seam validation) should not be silently
            % ignored just because the memory probe didn't run. If this is not what
            % you want, gate the NSegmentUser>1 branches below on fitting.autoMemManage.

            if fitting.autoMemManage && Nvoxel > max(probeSize)
        
                fprintf('Checking GPU memory requirements...\n');

                matlabPID     = feature('getpid');
                matlabPeak_MB = nan(1, numel(probeSize));   % absolute MATLAB peak, not delta

                for kp = 1:numel(probeSize)
                    mask_probe                  = zeros(size(mask));
                    mask_probe(1:probeSize(kp)) = 1;
                    fitting_probe               = fitting;
                    fitting_probe.iteration     = 100;      % run 100 iterations to make sure the CUDA memory pool warm-up
                    fitting_probe.repetition    = 1;
                    fitting_probe.start         = 'default';
                    fitting_probe.isDisplay     = false;
                    % fitting_probe still carries segmentOverlap/NSegmentUser, but
                    % this is harmless: modelObj.fit() never reads those fields,
                    % only find_optimal_segment_3D (this function) does, and fit()
                    % is not re-entered through this function during probing.
                
                    logFile   = strcat(tempname, '_gacelle_probe.csv');
                    cmd       = sprintf('timeout 60 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 5 > %s &', logFile);
                    system(cmd);
                    % Match by logFile (unique per call via tempname), not by
                    % process name. "pgrep -n nvidia-smi" grabs the most
                    % recently started nvidia-smi process system-wide, which is
                    % wrong if a prior crashed/interrupted session left one
                    % running, or if probes ever overlap. The "timeout 60"
                    % wrapper above is a second, independent safety net: even
                    % if this process is never explicitly killed below (hard
                    % crash between here and cleanup), it self-terminates
                    % after 60s regardless, so it can never become a
                    % long-running orphan writing an unbounded logfile.
                    [~, pidStr] = system(sprintf('pgrep -f "%s"', logFile));
                    nvidiaPID   = strtrim(pidStr);
                
                    % Other-process memory snapshot before fit
                    otherMem_before_MB = utils.get_other_process_memory(matlabPID);
                
                    try
                        [~, ~] = evalc('modelObj.fit(data, mask_probe, fitting_probe, varargin{:})');
                    catch ME
                        utils.kill_and_cleanup(nvidiaPID, logFile);
                        if contains(ME.message, 'out of memory', 'IgnoreCase', true)
                            warning('GACELLE:probeOOM', 'OOM at probe size %d', probeSize(kp));
                            continue
                        else
                            rethrow(ME);
                        end
                    end
                
                    pause(0.1);
                
                    % Other-process memory snapshot after fit
                    otherMem_after_MB  = utils.get_other_process_memory(matlabPID);
                
                    % Best estimate of other-process memory during probe peak:
                    % use max(before, after) - conservative, assumes worst-case contamination
                    otherMem_peak_MB   = max(otherMem_before_MB, otherMem_after_MB);
                
                    % Absolute peak total GPU usage from log (includes other processes)
                    totalPeak_MB       = utils.read_absolute_peak_from_log(logFile);
                
                    % MATLAB-only absolute peak
                    matlabPeak_MB(kp)  = max(0, totalPeak_MB - otherMem_peak_MB);
                
                    fprintf('  Probe %d/%d (N=%4d voxels): MATLAB peak = %.0f MiB (total=%.0f, other=%.0f)\n', ...
                        kp, numel(probeSize), probeSize(kp), ...
                        matlabPeak_MB(kp), totalPeak_MB, otherMem_peak_MB);
                
                    utils.kill_and_cleanup(nvidiaPID, logFile);
                end
                
                % Fit absolute MATLAB peak vs probe size
                % mem_matlab_peak = slope * Nvoxels + intercept
                validIdx  = ~isnan(matlabPeak_MB);
                coef      = polyfit(probeSize(validIdx), matlabPeak_MB(validIdx), 1);
                slope     = coef(1);      % MB per voxel (all costs: baseline + autodiff)
                intercept = coef(2);      % MB fixed MATLAB overhead

                % Predict full-problem MATLAB peak memory
                memPred_MB = polyval(coef, Nvoxel);
                
                % Compare against available VRAM from nvidia-smi (other-process-aware)
                memAvail_MB   = utils.get_available_vram();
                memBudget_MB  = memAvail_MB * safetyFactor;
                
                fprintf('Memory prediction:\n');
                fprintf('  Predicted MATLAB peak : %.0f MB\n', memPred_MB);
                fprintf('  Available VRAM (smi)  : %.0f MB\n', memAvail_MB);
                fprintf('  Budget (%.0f%%)         : %.0f MB\n', safetyFactor*100, memBudget_MB);
        
                if memAvail_MB < memPred_MB || NSegmentUser > 1
                    if memAvail_MB < memPred_MB
                        warning('GACELLE:memoryWarning', ...
                                'Predicted memory (%.2f MB) exceeds 100%% of available GPU memory (%.2f MB). Segmenting data.', ...
                                memPred_MB, memAvail_MB);
                    end

                    % Solve for max voxels per FIT segment (owned + halo):
                    % slope * NvoxPerSegFit + intercept <= memAvail
                    NvoxPerSegFit = floor((memAvail_MB - intercept) / slope);

                    if NvoxPerSegFit <= 0
                        error('GACELLE:memoryError', ...
                              'Insufficient GPU memory even for a single segment. Predicted fixed overhead (%.2f MB) already exceeds available memory (%.2f MB).', ...
                              intercept, memAvail_MB);
                    end

                    % Charge the halo against the budget BEFORE sizing owned ranges,
                    % so a fit segment (owned+halo) never exceeds NvoxPerSegFit.
                    % Use mean slice density as the per-slice voxel cost estimate,
                    % and the worst case of 2 halo faces (interior segment) so the
                    % owned-target is conservative for every segment, not just edges.
                    sliceDensity_  = squeeze(sum(mask, [1 2]));
                    meanSliceVox   = mean(sliceDensity_(sliceDensity_>0));
                    if isempty(meanSliceVox) || isnan(meanSliceVox); meanSliceVox = 0; end
                    haloVoxCost    = 2 * h * meanSliceVox;
                    NvoxPerSegOwned = max(1, NvoxPerSegFit - haloVoxCost);

                    if NvoxPerSegFit <= haloVoxCost
                        warning('GACELLE:haloBudget', ...
                            ['Overlap (h=%d slices) consumes the entire per-segment memory budget. ' ...
                             'Falling back to NvoxPerSegOwned=1 voxel/segment target; consider reducing ' ...
                             'fitting.segmentOverlap or using a GPU with more VRAM.'], h);
                    end

                    % Respect the user-requested minimum segment count as a FLOOR:
                    % NSegment can only be pushed UP from the memory-derived value,
                    % never down, so this option cannot cause an OOM by itself.
                    NSegmentMemory  = max(1, ceil(sum(sliceDensity_) / NvoxPerSegOwned));
                    NSegmentTarget  = max(NSegmentMemory, NSegmentUser);

                    % Build density-balanced OWNED slice boundaries so each segment
                    % has approximately equal owned voxel counts, honouring NSegmentTarget
                    ownedBoundaries = utils.build_balanced_boundaries(mask, NvoxPerSegOwned, NSegmentTarget);
                    NSegment        = numel(ownedBoundaries);
                    fprintf('Data divided into %d segments (target %d owned voxels/segment, halo=%d slices)\n', ...
                        NSegment, round(NvoxPerSegOwned), h);
                    if NSegment > 1
                        fprintf('The estimation may not be exactly the same as 1 segment.\n');
                    end

                    seg = utils.expand_segments_with_halo(ownedBoundaries, h, size(mask,3));

                else
                    fprintf('Full data fits in GPU memory (predicted %.2f MB / available %.2f MB)\n', ...
                        memPred_MB, memAvail_MB/safetyFactor);
                    seg      = struct('owned', {1:size(mask,3)}, 'fit', {1:size(mask,3)}, 'local', {1:size(mask,3)});
                    NSegment = 1;
                end
            
            else
                % Probe skipped (autoMemManage off, or too little data to probe
                % reliably). NSegmentUser is still honoured as a floor here - see
                % NOTE above - but with no memory information, "owned" boundaries
                % are simply equal-thickness slabs rather than density-balanced.
                if NSegmentUser > 1
                    ownedBoundaries = utils.build_balanced_boundaries(mask, ceil(nnz(mask)/NSegmentUser), NSegmentUser);
                    NSegment        = numel(ownedBoundaries);
                    seg             = utils.expand_segments_with_halo(ownedBoundaries, h, size(mask,3));
                else
                    seg      = struct('owned', {1:size(mask,3)}, 'fit', {1:size(mask,3)}, 'local', {1:size(mask,3)});
                    NSegment = 1;
                end
            end

        end

        function boundaries = build_balanced_boundaries(mask, NvoxPerSeg, NSegmentMin)
        % Divide slices into segments with approximately equal voxel counts,
        % where each segment stays <= NvoxPerSeg masked voxels.
        %
        % NSegmentMin (optional, default 1): floor on the number of segments,
        % e.g. from a user-requested minimum (fitting.NSegmentUser). Does not
        % reduce memory safety - it can only ever increase segment count, which
        % can only ever decrease per-segment voxel load.
        %
        % Strategy: compute cumulative voxel count across slices, then find
        % slice indices where cumulative count crosses multiples of the target
        % per-segment count.

            if nargin < 3 || isempty(NSegmentMin); NSegmentMin = 1; end
        
            sliceDensity = squeeze(sum(mask, [1 2]));   % [dims3 x 1]
            dims3        = size(mask, 3);
            totalVox     = sum(sliceDensity);
        
            % How many segments do we actually need?
            NSegment     = max(ceil(totalVox / NvoxPerSeg), NSegmentMin);
            targetPerSeg = totalVox / NSegment;          % equal voxel target per segment
        
            % Walk cumulative sum and cut when we cross each target boundary
            cumVox     = cumsum(sliceDensity);
            boundaries = cell(NSegment, 1);
            segStart   = 1;
        
            for ks = 1:NSegment
                if ks < NSegment
                    % Find the slice where cumulative voxels first reaches this
                    % segment's target, choosing the cut that minimises imbalance
                    target    = ks * targetPerSeg;
                    % Last slice before we exceed target
                    below     = find(cumVox < target, 1, 'last');
                    % First slice at or above target  
                    above     = find(cumVox >= target, 1, 'first');
        
                    if isempty(below)
                        % All slices exceed target - take just one slice
                        segEnd = segStart;
                    elseif isempty(above)
                        segEnd = dims3;
                    else
                        % Pick whichever cut gives closer to targetPerSeg voxels
                        vox_if_below = cumVox(below) - (ks-1)*targetPerSeg;
                        vox_if_above = cumVox(above) - (ks-1)*targetPerSeg;
                        if abs(vox_if_below - targetPerSeg) <= abs(vox_if_above - targetPerSeg)
                            segEnd = below;
                        else
                            segEnd = above;
                        end
                    end
                    % Guard: ensure we always make forward progress
                    segEnd = max(segEnd, segStart);
                else
                    % Last segment takes whatever remains
                    segEnd = dims3;
                end
        
                boundaries{ks} = segStart:segEnd;
                segStart       = segEnd + 1;
            end
        
            % Remove any empty segments (can occur with very sparse masks)
            boundaries = boundaries(~cellfun(@isempty, boundaries));
        
            % Diagnostic: report actual voxel counts per segment
            fprintf('Segment voxel counts (target = %d per segment):\n', round(targetPerSeg));
            for ks = 1:numel(boundaries)
                slices   = boundaries{ks};
                segVox   = sum(sliceDensity(slices));
                fprintf('  Segment %d: slices %d-%d, %d voxels (%.1f%% of target)\n', ...
                    ks, slices(1), slices(end), segVox, 100*segVox/targetPerSeg);
            end
        end

        function seg = expand_segments_with_halo(ownedBoundaries, h, dims3)
        % Expand a cell array of disjoint, contiguous OWNED slice ranges (as
        % returned by build_balanced_boundaries) into a struct array carrying
        % owned/fit/local geometry for halo-aware segmented fitting.
        %
        % Input
        %   ownedBoundaries : cell array of slice-index vectors, one per segment,
        %                     contiguous and exactly partitioning 1:dims3
        %   h               : halo width in slices, applied on INTERNAL faces only
        %                     (the true volume boundary, slice 1 / dims3, never
        %                     gets a halo - there's nothing there to borrow, and
        %                     single-pass fitting has the same one-sided edge)
        %   dims3           : total number of slices in the full volume, used to
        %                     clamp halo expansion at the true boundary
        %
        % Output
        %   seg : struct array with .owned, .fit, .local per segment (see
        %         find_optimal_segment_3D for field definitions). With h==0 this
        %         reduces to seg(k).fit == seg(k).owned == seg(k).local-shifted-
        %         to-1-based, i.e. legacy behaviour.

            NSegment = numel(ownedBoundaries);
            seg(NSegment) = struct('owned', [], 'fit', [], 'local', []);

            for ks = 1:NSegment
                owned = ownedBoundaries{ks};

                % Halo only on internal cut faces: segment 1 has no halo on its
                % low side (it IS the volume boundary), last segment has none on
                % its high side, for the same reason.
                loHalo = h * (ks > 1);
                hiHalo = h * (ks < NSegment);

                fitStart = max(1,     owned(1)   - loHalo);
                fitEnd   = min(dims3, owned(end) + hiHalo);
                fitRange = fitStart:fitEnd;

                seg(ks).owned = owned;
                seg(ks).fit   = fitRange;
                seg(ks).local = owned - fitRange(1) + 1;
            end

            % Warn when the halo eats a large fraction of the thinnest owned
            % segment - this is the combination that user-forced NSegment (high
            % NSegmentUser) plus nonzero overlap can produce: segments that
            % mostly refit their neighbours rather than their own data.
            if h > 0
                ownedThickness = cellfun(@numel, ownedBoundaries);
                thinnest       = min(ownedThickness);
                if h >= thinnest / 2
                    warning('GACELLE:haloVsOwnedThickness', ...
                        ['Halo width (h=%d) is large relative to the thinnest owned segment ' ...
                         '(%d slices). Segments will spend most of their compute refitting ' ...
                         'neighbouring (halo) slices rather than their own owned slices. ' ...
                         'Consider reducing fitting.segmentOverlap or fitting.NSegmentUser.'], ...
                        h, thinnest);
                end
            end
        end
        
        function [peakDelta_MiB,baseline_MiB,peak_MiB] = read_peak_from_log(logFile)
        % function peakDelta_MiB = read_peak_from_log(logFile)
        % get the peak memory usage from nvidia-smi log file

            try
                attempts = 0;
                while ~isfile(logFile) && attempts < 20
                    pause(0.05);
                    attempts = attempts + 1;
                end
        
                T    = readtable(logFile, 'FileType', 'text', 'Delimiter', ',', ...
                                 'VariableNamingRule', 'preserve');
                vals = T{:,1};
        
                if ~isnumeric(vals)
                    vals = str2double(erase(string(vals), ' MiB'));
                end
                vals = vals(~isnan(vals));
        
                if numel(vals) < 5
                    warning('GACELLE:memoryLog', ...
                        'Too few samples in log (%d) after reading %s.', numel(vals), logFile);
                    peak_MiB = max(vals);
                    return
                end
        
                % --- Discard startup noise ---
                % First 5% of samples may reflect nvidia-smi startup latency
                % and fit initialisation transients rather than steady pre-fit state
                nDiscard = max(2, round(0.05 * numel(vals)));
                vals     = vals(nDiscard+1:end);
        
                if numel(vals) < 3
                    warning('GACELLE:memoryLog', ...
                        'Too few samples after discarding startup portion (%d remaining).', numel(vals));
                    peak_MiB = max(vals);
                    return
                end
        
                % --- Baseline: median of next 10% after discarded portion ---
                % Median is robust to any residual transients in the early window
                nBaseline    = max(3, round(0.10 * numel(vals)));
                baseline_MiB = median(vals(1:nBaseline));
        
                % --- Peak: maximum of remaining samples after baseline window ---
                peak_MiB     = max(vals(nBaseline+1:end));
        
                % --- Delta: memory cost attributable to the fit ---
                peakDelta_MiB = peak_MiB - baseline_MiB;
        
                if peakDelta_MiB < 0
                    warning('GACELLE:memoryLog', ...
                        'Negative delta (baseline=%.0f, peak=%.0f MiB). Background activity may be interfering.', ...
                        baseline_MiB, peak_MiB);
                    peakDelta_MiB = 0;
                end
        
                fprintf('    [mem log] samples=%d, discarded=%d, baseline=%.0f MiB, peak=%.0f MiB, delta=%.0f MiB\n', ...
                    numel(vals)+nDiscard, nDiscard, baseline_MiB, peak_MiB, peakDelta_MiB);
        
            catch ME
                warning('GACELLE:memoryLog', 'Could not read log %s: %s', logFile, ME.message);
                g             = gpuDevice;
                peakDelta_MiB = (g.TotalMemory - g.FreeMemory) / 1024^2;
            end
        end
        
        function [memory, time, cmd_output] = run_and_profile(cmd, interval_ms)
        % =========================================================================
        % utils.run_and_profile  —  profile GPU memory and wall-clock time for any
        %                           GACELLE command run from the caller workspace.
        %
        % USAGE
        %   [memory, time, cmd_output] = utils.run_and_profile(cmd)
        %   [memory, time, cmd_output] = utils.run_and_profile(cmd, interval_ms)
        %
        % INPUT
        %   cmd         : (char) Command string exactly as you would type it at the
        %                 command line or in a script, e.g.:
        %                   'out = objGPU.estimate(y, mask, [], fitting);'
        %                 All variables referenced must exist in the caller
        %                 workspace. The function uses evalin('caller',...) so any
        %                 variable visible to the calling script is accessible.
        %                 NOTE: this utility is designed to be called directly from
        %                 a script or the command line, not from inside a function.
        %
        %   interval_ms : (optional, default 500) nvidia-smi polling interval in
        %                 milliseconds. Smaller values give finer time resolution
        %                 but produce larger log files for long runs.
        %
        % OUTPUT
        %   memory      : struct with fields
        %                   .total_MB       — 1-D array of raw nvidia-smi GPU memory
        %                                     readings (MiB), one per poll, all
        %                                     processes on the GPU
        %                   .matlab_MB      — 1-D array of best-estimate MATLAB-only
        %                                     memory (total minus other-process peak).
        %                                     Assumes other-process usage is roughly
        %                                     constant during the run; less reliable
        %                                     on busy shared HPC nodes
        %                   .timestamps_s   — 1-D array of elapsed seconds matching
        %                                     each reading (relative to cmd start)
        %                   .peak_total_MB  — scalar peak of total_MB
        %                   .peak_matlab_MB — scalar peak of matlab_MB
        %
        %   time        : struct with fields
        %                   .elapsed_s    — wall-clock elapsed time in seconds
        %
        %   cmd_output  : the variable assigned by cmd, if cmd assigns exactly one
        %                 output variable (detected by parsing the left-hand side).
        %                 Empty if cmd assigns nothing or assigns multiple variables.
        %
        % EXAMPLE
        %   fitting.iteration = 4000;
        %   [mem, t, out] = utils.run_and_profile( ...
        %       'out = objGPU.estimate(y, mask, [], fitting);', 200);
        %
        %   figure;
        %   plot(mem.timestamps_s, mem.total_MB, 'DisplayName', 'Total (all processes)');
        %   hold on;
        %   plot(mem.timestamps_s, mem.matlab_MB, 'DisplayName', 'MATLAB only (estimated)');
        %   xlabel('Time (s)'); ylabel('GPU memory used (MiB)');
        %   legend; title('GPU memory profile');
        %   fprintf('Peak GPU memory (total):  %.0f MiB\n', mem.peak_total_MB);
        %   fprintf('Peak GPU memory (MATLAB): %.0f MiB\n', mem.peak_matlab_MB);
        %   fprintf('Elapsed time:             %.1f s\n',   t.elapsed_s);
        % =========================================================================
            % --- defaults ---------------------------------------------------------
            if nargin < 2 || isempty(interval_ms)
                interval_ms = 5;
            end
        
            % --- parse LHS variable name from cmd --------------------------------
            % Matches single-variable assignment: out = ...
            % Multi-output patterns [a,b] = ... are not supported; cmd_output = [].
            lhs_token  = regexp(cmd, '^\s*(\w+)\s*=', 'tokens', 'once');
            has_lhs    = ~isempty(lhs_token);
            lhs_name   = '';
            if has_lhs
                lhs_name = lhs_token{1};
            end
        
            % --- get MATLAB PID for other-process subtraction --------------------
            matlabPID = feature('getpid');
        
            % --- prepare nvidia-smi log ------------------------------------------
            logFile = strcat(tempname, '_gacelle_profile.csv');
        
            cmd_smi = sprintf( ...
                'timeout 600 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms %d > %s &', ...
                round(interval_ms), logFile);
        
            system(cmd_smi);
        
            % Give nvidia-smi a moment to start and write its first line
            pause(0.05);
        
            % Retrieve nvidia-smi PID for clean shutdown. Match by logFile
            % (unique per call via tempname), not by process name - "pgrep -n
            % nvidia-smi" grabs the most recently started nvidia-smi process
            % system-wide, which is wrong if a prior crashed/interrupted
            % session left one running. The "timeout 600" wrapper above is a
            % second, independent safety net: profiled commands are expected
            % to run longer than probes, but even a profiled run that hangs
            % or a session that crashes before cleanup cannot leave this
            % process running indefinitely.
            [~, pidStr] = system(sprintf('pgrep -f "%s"', logFile));
            nvidiaPID   = strtrim(pidStr);
        
            % --- snapshot other-process memory before cmd ------------------------
            otherMem_before_MB = utils.get_other_process_memory(matlabPID);
        
            % --- run the command -------------------------------------------------
            t_start = tic;
        
            try
                evalin('caller', cmd);
            catch ME
                utils.kill_and_cleanup(nvidiaPID, logFile);
                rethrow(ME);
            end
        
            elapsed_s = toc(t_start);
        
            % --- snapshot other-process memory after cmd -------------------------
            otherMem_after_MB = utils.get_other_process_memory(matlabPID);
        
            % Conservative estimate: assume worst-case other-process usage during run
            otherMem_peak_MB = max(otherMem_before_MB, otherMem_after_MB);
        
            % --- shut down nvidia-smi (allow final writes to flush first) -------
            pause(0.15);
        
            % --- parse log and compute MATLAB-only series ------------------------
            % (read the log BEFORE deleting it, which kill_and_cleanup does below)
            memory = utils.run_and_profile_parse_log_(logFile, elapsed_s, otherMem_peak_MB);
        
            % --- package time ----------------------------------------------------
            time.elapsed_s = elapsed_s;
        
            % --- retrieve cmd output from caller workspace -----------------------
            cmd_output = [];
            if has_lhs
                try
                    cmd_output = evalin('caller', lhs_name);
                catch
                    % variable may not have been created (e.g. cmd errored quietly)
                end
            end
        
            % --- clean up nvidia-smi process and log file ------------------------
            utils.kill_and_cleanup(nvidiaPID, logFile);
        
        end % run_and_profile

        function memory = run_and_profile_parse_log_(logFile, elapsed_s, otherMem_peak_MB)
        % Read nvidia-smi CSV log and return the memory struct.
        %
        % Timestamps are assigned by uniform spacing across elapsed_s — a
        % reasonable approximation for diagnostic use at typical polling intervals.
        
            memory = struct( ...
                'total_MB',       [], ...
                'matlab_MB',      [], ...
                'timestamps_s',   [], ...
                'peak_total_MB',  NaN, ...
                'peak_matlab_MB', NaN);
        
            if ~isfile(logFile)
                warning('GACELLE:run_and_profile:noLog', ...
                    'nvidia-smi log not found. Is nvidia-smi available on this system?');
                return
            end
        
            try
                raw = readtable(logFile, ...
                    'ReadVariableNames', false, ...
                    'FileType',          'text', ...
                    'Delimiter',         '\n');
                vals = raw{:,1};
        
                if iscell(vals)
                    vals = cellfun(@str2double, vals);
                end
        
                vals(isnan(vals)) = [];
        
                if isempty(vals)
                    warning('GACELLE:run_and_profile:emptyLog', ...
                        'nvidia-smi log is empty. Polling may not have captured any samples.');
                    return
                end
        
                n          = numel(vals);
                timestamps = linspace(0, elapsed_s, n)';
                matlab_MB  = max(0, vals - otherMem_peak_MB);
        
                memory.total_MB       = vals(:);
                memory.matlab_MB      = matlab_MB(:);
                memory.timestamps_s   = timestamps;
                memory.peak_total_MB  = max(vals);
                memory.peak_matlab_MB = max(matlab_MB);
        
            catch ME
                warning('GACELLE:run_and_profile:parseFail', ...
                    'Failed to parse nvidia-smi log: %s', ME.message);
            end
        
        end % run_and_profile_parse_log_

        %%%%%%%%%%%%%%%%%%%
        % compute masked statistics
        function val = min_masked(img,mask)
            if size(mask,ndims(mask)) ~= size(img,ndims(img))
                mask = repmat(mask,[ones(1,ndims(img)-1) ndims(img)]);
            end
            val = min(img(mask>0));
        end

        function val = max_masked(img,mask)
            if size(mask,ndims(mask)) ~= size(img,ndims(img))
                mask = repmat(mask,[ones(1,ndims(img)-1) ndims(img)]);
            end
            val = max(img(mask>0));
        end

        function val = prctile_masked(img,mask,percentile)
            if size(mask,ndims(mask)) ~= size(img,ndims(img))
                mask = repmat(mask,[ones(1,ndims(img)-1) ndims(img)]);
            end
            val = prctile(img(mask>0),percentile);
        end

        function val = mean_masked(img,mask)
            if size(mask,ndims(mask)) ~= size(img,ndims(img))
                mask = repmat(mask,[ones(1,ndims(img)-1) size(img,ndims(img))]);
            end
            val = mean(img(mask>0));
        end

        function val = nnz(img)
            val = numel(img(img~=0));
        end

        % % This function create a full out structure variable if the data is divided into multiple segments
        % function out = restore_segment_structure(out,out_tmp,slice,ksegment)
        % % Input
        % % ---------
        % % out       : askadam out structure final output 
        % % out_tmp   : temporary out structure of each segment
        % % slice     : slices where the segment belongs to
        % % ksegment  : current segment number
        % % 
        % 
        %     % reformat out structure
        %     fn1 = fieldnames(out_tmp);
        %     for kfn1 = 1:numel(fn1)
        %         fn2 = fieldnames(out_tmp.(fn1{kfn1}));
        %         for kfn2 = 1:numel(fn2)
        %             if isscalar(out_tmp.(fn1{kfn1}).(fn2{kfn2})) % scalar value
        %                 out.(fn1{kfn1}).(fn2{kfn2})(ksegment) = out_tmp.(fn1{kfn1}).(fn2{kfn2});
        %             else
        %                 % image result
        %                 try
        %                     if ksegment == 1
        %                         out.(fn1{kfn1}).(fn2{kfn2}) = out_tmp.(fn1{kfn1}).(fn2{kfn2});
        %                     else
        %                         out.(fn1{kfn1}).(fn2{kfn2})(:,:,slice,:,:) = out_tmp.(fn1{kfn1}).(fn2{kfn2});
        %                     end
        %                 catch
        %                     if ksegment == 1
        %                         out.(fn1{kfn1}).(fn2{kfn2}) = out_tmp.(fn1{kfn1}).(fn2{kfn2});
        %                     else
        %                         out.(fn1{kfn1}).(fn2{kfn2}) = cat(1,out.(fn1{kfn1}).(fn2{kfn2}) ,out_tmp.(fn1{kfn1}).(fn2{kfn2}));
        %                     end
        %                 end
        %             end
        % 
        %         end
        %     end
        % end

        function out = restore_segment_structure(out, out_tmp, slice, ksegment)
        % Restore segmented fitting output into a single output structure.
        %
        % Handles fields of any shape:
        %   - Scalar         : collected into a vector across segments
        %   - 3D image       : inserted at correct slice indices along dim 3
        %   - ND image       : inserted at correct slice indices along dim 3
        %   - 2D matrix      : concatenated along dim 2 (voxel dimension in askadam)
        %   - 1D vector      : concatenated along dim 1
        %   - Char/string    : kept from first segment only
        %   - Nested struct  : recursed into (handles out.final, out.min, etc.)
        
            fn1 = fieldnames(out_tmp);
            for kfn1 = 1:numel(fn1)
                field1 = fn1{kfn1};
                val    = out_tmp.(field1);
        
                if isstruct(val)
                    % Recurse one level (handles out.final.X, out.min.X, etc.)
                    fn2 = fieldnames(val);
                    for kfn2 = 1:numel(fn2)
                        field2 = fn2{kfn2};
                        out.(field1).(field2) = utils.restore_field( ...
                            utils.get_field_safe(out, field1, field2), ...
                            val.(field2), slice, ksegment);
                    end
                else
                    % Top-level non-struct field (e.g. out.mask)
                    out.(field1) = utils.restore_field( ...
                        utils.get_field_safe(out, field1), ...
                        val, slice, ksegment);
                end
            end
        end

        function existing = get_field_safe(out, varargin)
        % Safely retrieve a (possibly absent) field, returning [] if missing.
            try
                existing = out;
                for k = 1:numel(varargin)
                    existing = existing.(varargin{k});
                end
            catch
                existing = [];
            end
        end
        
        function merged = restore_field(existing, new_val, slice, ksegment)
        % Merge new_val from one segment into the existing accumulated value.
        
            % Non-numeric types: keep from first segment, ignore subsequent
            if ischar(new_val) || isstring(new_val) || islogical(new_val) && isscalar(new_val)
                if ksegment == 1
                    merged = new_val;
                else
                    merged = existing;
                end
                return
            end
        
            % Empty: pass through
            if isempty(new_val)
                merged = new_val;
                return
            end
        
            sz  = size(new_val);
            nd  = ndims(new_val);
        
            % --- Scalar numeric ---
            if isscalar(new_val)
                % Accumulate one value per segment into a growing vector
                if ksegment == 1
                    merged = new_val;
                else
                    merged = [existing, new_val];
                end
                return
            end
        
            % --- Spatially-indexed array: 3rd dim matches slice count ---
            % This covers 3D, 4D, 5D parameter maps
            if nd >= 3 && sz(3) == numel(slice)
                if ksegment == 1
                    % Pre-allocate full output on first segment using total slice info
                    % We don't know total slices yet so just store; will expand later
                    merged = new_val;
                else
                    % Insert at correct slice positions along dim 3
                    % Works for any number of trailing dimensions
                    idx                  = repmat({':'}, 1, nd);
                    idx{3}               = slice;
                    merged               = existing;
                    merged(idx{:})       = new_val;
                end
                return
            end
        
            % --- 2D matrix: rows=measurements, cols=voxels (askadam residual format) ---
            if nd == 2 && sz(2) > 1
                if ksegment == 1
                    merged = new_val;
                else
                    merged = cat(2, existing, new_val);  % concatenate along voxel dim
                end
                return
            end
        
            % --- 1D vector ---
            if nd == 2 && sz(2) == 1
                if ksegment == 1
                    merged = new_val;
                else
                    merged = cat(1, existing, new_val);
                end
                return
            end

            if nd == 3 && isequal(size(existing,2:3), size(new_val,2:3))
                if ksegment == 1
                     merged = new_val;
                else
                    merged = cat(1, existing, new_val);
                end
                return
            end
        
            % --- Fallback: store from first segment, warn on subsequent ---
            if ksegment == 1
                merged = new_val;
            else
                warning('GACELLE:restoreSegment', ...
                    'Cannot determine how to merge field of size [%s] along segments. Keeping first segment value.', ...
                    num2str(sz));
                merged = existing;
            end
        end

        function out = crop_segment_output(out_tmp, seg)
        % Crop a segment's FIT (haloed) output down to its OWNED sub-range along
        % the slice axis, before restore_segment_structure writes it back at
        % seg.owned. Mirrors restore_segment_structure's struct-walk shape, but
        % reads (crops) instead of writes (inserts).
        %
        % Input
        %   out_tmp : output structure from this.fit() on the haloed segment,
        %             i.e. spatially indexed 1:numel(seg.fit) along the slice axis
        %   seg     : single segment's geometry struct, with .owned, .fit, .local
        %             as returned by find_optimal_segment_3D / expand_segments_with_halo
        %
        % When seg.fit and seg.owned are identical (h==0, or this is a 1-segment
        % run), crop_field below is a no-op (localRange == 1:numel(fitRange)), so
        % this function has zero effect on legacy (no-halo) runs.

            fn1 = fieldnames(out_tmp);
            for kfn1 = 1:numel(fn1)
                field1 = fn1{kfn1};
                val    = out_tmp.(field1);

                if isstruct(val)
                    fn2 = fieldnames(val);
                    for kfn2 = 1:numel(fn2)
                        field2 = fn2{kfn2};
                        out.(field1).(field2) = utils.crop_field(val.(field2), seg);
                    end
                else
                    out.(field1) = utils.crop_field(val, seg);
                end
            end
        end

        function cropped = crop_field(val, seg)
        % Crop val along its slice axis from seg.fit-indexing down to seg.local
        % (the owned sub-range within the fitted segment), using the same shape
        % dispatch order as restore_field so the two functions interpret any
        % given field's shape identically and cannot silently diverge.
        %
        % Fields with no slice axis under this dispatch (scalars accumulated
        % per-segment, and the 2D [Nmeasurement, Nvoxel] voxel-flattened askadam
        % residual format) are passed through unchanged, with no crop and no
        % warning - same treatment restore_field already gives this shape
        % (concatenation along the voxel dimension, not slice-axis insertion),
        % since it is voxel-flattened by design and never carries a contiguous
        % slice axis to begin with.

            localRange  = seg.local;
            fitRangeLen = numel(seg.fit);

            % Non-numeric / scalar-logical: nothing to crop, identical to restore_field's
            % handling - these are kept-from-first-segment values, not per-slice data.
            if ischar(val) || isstring(val) || (islogical(val) && isscalar(val))
                cropped = val;
                return
            end

            if isempty(val)
                cropped = val;
                return
            end

            sz = size(val);
            nd = ndims(val);

            % --- Scalar numeric: no slice axis to crop, pass through ---
            if isscalar(val)
                cropped = val;
                return
            end

            % --- Spatially-indexed array: 3rd dim matches the FIT (haloed) extent ---
            if nd >= 3 && sz(3) == fitRangeLen
                idx        = repmat({':'}, 1, nd);
                idx{3}     = localRange;
                cropped    = val(idx{:});
                return
            end

            % --- 2D voxel-flattened (askadam residual format), e.g. [Nmeasurement,
            % Nvoxel]: no slice axis by design (kept unmasked/flattened specifically
            % to avoid the memory cost of a 4D/5D spatial representation). Pass
            % through unchanged - restore_segment_structure already concatenates
            % this shape correctly along the voxel dimension regardless of crop.
            if nd == 2 && sz(2) > 1
                cropped = val;
                return
            end

            % --- 1D vector: same - no slice axis, pass through ---
            if nd == 2 && sz(2) == 1
                cropped = val;
                return
            end

            % --- Fallback: unrecognised shape, pass through ---
            cropped = val;
        end
        
         % initialise parameters
         function parameters = initialise_x0(dims,modelParams,startingPoint)
            
            for k = 1:numel(modelParams)
                parameters.(modelParams{k}) = ones(dims,'single') *startingPoint(k);
            end

         end

         function txt = logical2string(trueFalse)
             trueFalse = logical(trueFalse);
             if trueFalse
                 txt = 'true';
             else
                 txt = 'false';
             end
         end
    
         % make sure all network parameters stay between 0 and 1
        function parameters = set_boundary(parameters,ub,lb)

            field = fieldnames(parameters);
            for k = 1:numel(field)
                parameters.(field{k})   = max(parameters.(field{k}),lb(k)); % Lower bound     
                parameters.(field{k})   = min(parameters.(field{k}),ub(k)); % upper bound

            end

        end

        function [neighbours, dr, edgeLength] = get_surface_neighbours(surf_dir, depth, hemisphere)
        % [neighbours, dr, edgeLength] = utils.get_surface_neighbours(surf_dir, depth, hemisphere)
        %
        % Input
        % --------------
        % surf_dir      : directory containing FreeSurfer surface files (lh/rh.white/pial)
        % depth         : cortical depth from white matter surface, [0,1] (default 0.5)
        % hemisphere    : cell array subset of {'lh','rh'}, order determines dim3 order
        %                 in the output (default {'lh','rh'}, reproducing the original
        %                 get_surface_neightbour.m behaviour exactly)
        %
        % Output
        % --------------
        % neighbours    : [1, Nvertex, Nhemi, maxNeighbours] vertex neighbour indices,
        %                  broadcast-ready against a [1,Nvertex,Nhemi] parameter map
        % dr            : [1, Nvertex, Nhemi, maxNeighbours, 3] per-axis edge vector to
        %                  each neighbour. Kept for any future directional/anisotropic
        %                  use; isotropic surface TV (surface_total_variation.m) uses
        %                  edgeLength below instead, not this.
        % edgeLength    : [1, Nvertex, Nhemi, maxNeighbours] scalar Euclidean edge length
        %                  to each neighbour (= sqrt(sum(dr.^2,5))), precomputed once
        %                  here since it's fixed mesh geometry - callers doing per-
        %                  iteration optimisation (e.g. surface TV inside askadam's loss)
        %                  should use this rather than recomputing it every iteration.
        %
        % Description: computes per-vertex mesh adjacency and edge vectors on the
        % mid-cortical surface, for use in surface-based spatial TV regularisation
        % (see surface_total_variation.m). Model-agnostic; any surface-fitting model
        % can call this directly.
        %
        % Note: when hemisphere has >1 entry, all requested hemispheres must have
        % the same vertex count to be concatenated along dim3 (true for fsaverage
        % by construction; NOT generally true for native subject surfaces). This
        % is checked explicitly and errors clearly rather than failing inside cat().
        % maxNeighbours, by contrast, commonly *does* differ between hemispheres
        % even on fsaverage (local mesh topology, not global symmetry) and is
        % padded to a common width below rather than assumed equal.
        %
        % Kwok-Shing Chan @ MGH
        % kchan2@mgh.harvard.edu
        %
        % Date created: 15 April 2025
        % Date modified: 3 July 2026 (added edgeLength as a third, precomputed
        %                 output - surface_total_variation.m now takes edgeLength
        %                 directly instead of dr, so this scalar-distance reduction
        %                 happens once per geometry instead of once per optimiser
        %                 iteration; generalised from hardcoded lh+rh to arbitrary
        %                 hemisphere subset; pad maxNeighbours per hemisphere instead
        %                 of assuming equal; explicit vertex-count guard across
        %                 hemispheres; folded in the [1,Nvertex,Nhemi,...] permute
        %                 previously done by hand at each call site; moved from a
        %                 standalone script into utils.m for model-agnostic reuse)
        %
            if nargin < 2 || isempty(depth);      depth      = 0.5;             end
            if nargin < 3 || isempty(hemisphere); hemisphere = {'lh','rh'};     end
            if ~iscell(hemisphere); hemisphere = cellstr(hemisphere); end

            validHemi = {'lh','rh'};
            if isempty(hemisphere) || any(~ismember(hemisphere, validHemi))
                error('GACELLE:invalidHemisphere', ...
                    'hemisphere must be a non-empty cell array from {''lh'',''rh''}, got {%s}.', ...
                    strjoin(cellfun(@(x) sprintf('''%s''',x), hemisphere, 'UniformOutput', false), ', '));
            end

            if exist('read_surf', 'file') ~= 2
                error('GACELLE:freesurferNotFound', ...
                    'read_surf.m not found on path. Surface neighbour computation requires the FreeSurfer MATLAB toolbox (matlab/ subdirectory of a FreeSurfer install) to be added to path.');
            end

            if ~isfolder(surf_dir)
                error('GACELLE:surfDirNotFound', 'surf_dir does not exist: %s', surf_dir);
            end

            % --- pass 1: compute per-hemisphere adjacency, ragged maxNeighbours ---
            Nhemi                 = numel(hemisphere);
            neighbourPerHemi      = cell(Nhemi, 1);
            drPerHemi             = cell(Nhemi, 1);
            paddingPerHemi        = cell(Nhemi, 1);
            numVerticesPerHemi    = zeros(Nhemi, 1);
            maxNeighboursPerHemi  = zeros(Nhemi, 1);

            for kh = 1:Nhemi

                % Load white matter surface
                [vertices_white, faces_white] = read_surf(fullfile(surf_dir, strcat(hemisphere{kh}, '.white')));
                % Load pial surface
                [vertices_pial, ~]            = read_surf(fullfile(surf_dir, strcat(hemisphere{kh}, '.pial')));

                % Interpolate vertices to the requested cortical depth
                vertices_mid = vertices_white + depth * (vertices_pial - vertices_white);

                faces = faces_white + 1;  % face index starts from 0 in FreeSurfer files

                % Build adjacency list from faces
                numVertices   = size(vertices_white, 1);
                neighbourList = cell(numVertices, 1);
                for i = 1:size(faces, 1)
                    for j = 1:3
                        vertex = faces(i, j);
                        neighbourList{vertex} = unique([neighbourList{vertex}, faces(i, mod(j, 3) + 1), faces(i, mod(j + 1, 3) + 1)]);
                    end
                end

                maxNeighbours_kh = max(cellfun(@numel, neighbourList));

                neighbourArray_tmp = nan(numVertices, maxNeighbours_kh);
                for i = 1:numVertices
                    neighbourArray_tmp(i, 1:numel(neighbourList{i})) = neighbourList{i};
                end

                % replace invalid (padding) neighbour entries with self index, so
                % downstream dr = 0 for those and they contribute nothing to TV.
                % isPadding_kh records exactly which entries these are, so later
                % steps can distinguish "expected padding" from a genuine
                % zero-length edge (distinct connected vertices at coincident
                % positions - a real mesh defect) rather than inferring it from
                % the value being zero, which cannot tell the two apart.
                invalidIndices = isnan(neighbourArray_tmp);
                isPadding_kh    = invalidIndices;
                vertexNum       = repmat((1:numVertices).', 1, maxNeighbours_kh);
                neighbourArray_tmp(invalidIndices) = vertexNum(invalidIndices);

                xNeighbour = reshape(vertices_mid(neighbourArray_tmp(:), 1), size(neighbourArray_tmp));
                yNeighbour = reshape(vertices_mid(neighbourArray_tmp(:), 2), size(neighbourArray_tmp));
                zNeighbour = reshape(vertices_mid(neighbourArray_tmp(:), 3), size(neighbourArray_tmp));

                dx = xNeighbour - vertices_mid(:,1);
                dy = yNeighbour - vertices_mid(:,2);
                dz = zNeighbour - vertices_mid(:,3);

                neighbourPerHemi{kh}     = neighbourArray_tmp;      % [vertex, neighbour]
                drPerHemi{kh}            = cat(3, dx, dy, dz);      % [vertex, neighbour, coord]
                paddingPerHemi{kh}       = isPadding_kh;            % [vertex, neighbour]
                numVerticesPerHemi(kh)   = numVertices;
                maxNeighboursPerHemi(kh) = maxNeighbours_kh;
            end

            % --- guard: hemispheres must share vertex count to concatenate ---
            if Nhemi > 1 && numel(unique(numVerticesPerHemi)) > 1
                error('GACELLE:hemisphereVertexMismatch', ...
                    ['Requested hemispheres have different vertex counts (%s) and cannot be ' ...
                     'concatenated. This is expected for native subject surfaces - resample to ' ...
                     'a common template (e.g. fsaverage) first, or process hemispheres separately.'], ...
                    num2str(numVerticesPerHemi(:).'));
            end
            numVertices = numVerticesPerHemi(1);

            % --- pass 2: pad each hemisphere's ragged maxNeighbours to the common max ---
            maxNeighbours = max(maxNeighboursPerHemi);
            neighbours    = [];
            dr            = [];
            isPadding     = [];
            for kh = 1:Nhemi
                padWidth = maxNeighbours - maxNeighboursPerHemi(kh);
                if padWidth > 0
                    % pad with self-index (-> zero dr, no contribution to TV), same
                    % convention already used above for ragged per-vertex neighbour counts
                    selfPad               = repmat((1:numVertices).', 1, padWidth);
                    neighbourPerHemi{kh}  = [neighbourPerHemi{kh}, selfPad];
                    drPerHemi{kh}         = cat(2, drPerHemi{kh}, zeros(numVertices, padWidth, 3));
                    paddingPerHemi{kh}    = [paddingPerHemi{kh}, true(numVertices, padWidth)];
                end
                neighbours = cat(3, neighbours, neighbourPerHemi{kh});   % [vertex, neighbour, hemi]
                dr         = cat(4, dr,         drPerHemi{kh});          % [vertex, neighbour, coord, hemi]
                isPadding  = cat(3, isPadding,  paddingPerHemi{kh});     % [vertex, neighbour, hemi]
            end

            % --- assemble into [1, Nvertex, Nhemi, maxNeighbours(,3)] broadcast convention ---
            neighbours = permute(neighbours, [1 3 2]);        % -> [vertex, hemi, neighbour]
            dr         = permute(dr,         [1 4 2 3]);      % -> [vertex, hemi, neighbour, coord]
            isPadding  = permute(isPadding,  [1 3 2]);        % -> [vertex, hemi, neighbour]
            neighbours = permute(neighbours, [4 1 2 3]);      % -> [1, vertex, hemi, neighbour]
            dr         = permute(dr,         [5 1 2 3 4]);    % -> [1, vertex, hemi, neighbour, coord]
            isPadding  = permute(isPadding,  [4 1 2 3]);      % -> [1, vertex, hemi, neighbour]

            % scalar edge length, computed once here rather than per-iteration by
            % callers - see header note above
            edgeLength = sqrt(sum(dr.^2, 5));

            % --- guard against a genuine zero-length edge being mistaken for padding ---
            % Padding entries are zero-length by construction (self-indexed -> dr=0)
            % and are safe to replace with a large sentinel below. A zero-length
            % entry that is NOT padding means two distinct, mesh-connected vertices
            % sit at coincident positions - a real surface defect, not an expected
            % condition - so it is reported rather than silently absorbed into the
            % same fix.
            degenerateEdge = (edgeLength == 0) & ~isPadding;
            if any(degenerateEdge(:))
                warning('GACELLE:degenerateSurfaceEdge', ...
                    ['%d non-padding mesh edge(s) have zero length (two distinct connected ' ...
                     'vertices at coincident positions). These will still safely avoid division ' ...
                     'by zero (only padding entries are sentinel-substituted below), but a ' ...
                     'zero-length real edge indicates a degenerate input surface and is worth ' ...
                     'inspecting.'], nnz(degenerateEdge));
            end

            % Replace padding entries' zero edge length with a large sentinel so
            % downstream division (theta-thetaNeighbours)./edgeLength never hits
            % 0/0: the numerator for a padding entry is exactly zero by construction
            % (self-indexed, theta(v)-theta(v)), so the sentinel's magnitude only
            % needs to clear single-precision range, not match any real length scale -
            % 0/sentinel = 0 exactly regardless of how large sentinel is.
            edgeLengthSentinel        = 1e6;
            % edgeLength(isPadding>0)   = edgeLengthSentinel;
            edgeLength(edgeLength==0) = edgeLengthSentinel;

        end
    
    end
   
end