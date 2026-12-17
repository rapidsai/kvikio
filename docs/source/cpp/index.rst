C++ API
========

Writing rows from a padded host buffer
--------------------------------------

``FileHandle::pwrite`` takes a contiguous memory range. If a buffer stores
four payload bytes per row with a six-byte stride, writing all 12 bytes from
two rows also writes their padding. To write only the eight payload bytes in
row order, copy bytes ``[0, 4)`` and ``[6, 10)`` into adjacent ranges of a
scratch buffer, then pass that buffer and its eight-byte length to
``FileHandle::pwrite``. Keep the scratch buffer alive and unchanged until
the returned future completes.

On Linux, a separate buffered POSIX path can pass the two row spans to
``pwritev`` instead. This avoids the packing copy but needs enough write
calls for all the spans when the layout exceeds the system's vector limit.
In a `buffered Linux experiment <https://github.com/rapidsai/kvikio/issues/826#issuecomment-7791333509>`_
writing 8 MiB of payload per trial, the faster method depended on row width:

.. list-table:: Overlayfs median elapsed time (two runs)
   :header-rows: 1

   * - Row payload + padding
     - Pack + POSIX ``pwrite``
     - POSIX ``pwritev``
   * - 4 KiB + 1 KiB
     - 2.278 / 2.126 ms
     - 1.239 / 1.174 ms
   * - 64 B + 16 B
     - 2.060 / 1.982 ms
     - 7.341 / 6.932 ms

These are not KvikIO or GPUDirect Storage timings. Both methods reused their
scratch buffer or vector descriptors and excluded ``fsync``. Measure on your
own layout and filesystem rather than choosing a row-size cutoff from this
example.

.. doxygennamespace:: kvikio
   :members:
