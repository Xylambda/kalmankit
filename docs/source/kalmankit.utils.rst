kalmankit.utils module
======================

.. automodule:: kalmankit.utils
   :members:
   :undoc-members:
   :show-inheritance:

Shared RTS correction
---------------------

All three smoothers use the same backward correction after prediction.
Its implementation helper is documented here to keep the equations in one
place; it is not part of the public API.

.. autofunction:: kalmankit.utils._smooth_update
