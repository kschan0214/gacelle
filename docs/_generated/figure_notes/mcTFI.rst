.. list-table:: mcTFI · 16 slice(s) · 123520 voxels
   :header-rows: 1

   * - Fit
     - Time
     - chi (median)
     - R2star (median)
     - R-hat
   * - askadam, no TV
     - 150.5 s
     - 0.0004482
     - 19.76
     - —
   * - askadam, lambdaTV 0.01
     - 168.9 s
     - 0.0004854
     - 19.76
     - —

The susceptibility map from the multi-echo phase (background field removed internally by gpuPDF from the SEPIA total field). The morphology-masked TV (``lambdaTV`` 0.01) removes most of the streaking and noise of the unregularised fit. R2* is fitted jointly and is the same in both. ``lambdaTV`` is a mean over voxels; recalibrate it on your data (a scan of 1e-3 to 1e-1 is a good start).

