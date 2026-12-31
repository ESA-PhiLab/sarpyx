from typing import Dict, Any, Optional, Union, Tuple, Callable, List
from ._shared_utils import (
    cleanup_variables, flush_mem, initialize_params, multiply, multiply_inplace,
    print_memory, timing_decorator_factory,
)
try:
    import torch
except ImportError:
    print('Unable to import torch module')
    torch = None
import numpy as np


__VTIMING__ = False
timing_decorator = timing_decorator_factory(lambda: __VTIMING__)


# ---------- Padding/Trimming function ----------
def pad_array(
    array: Union[np.ndarray, torch.Tensor],
    left: int = 0,
    right: int = 0,
    top: int = 0,
    bottom: int = 0,
    mode: str = 'constant',
    constant_value: float = 0.0
) -> Union[np.ndarray, torch.Tensor]:
    """Pad array with specified padding on each side.
    
    Args:
        array: Input array to pad.
        left: Number of elements to pad on the left (axis=1 for 2D).
        right: Number of elements to pad on the right (axis=1 for 2D).
        top: Number of elements to pad on the top (axis=0 for 2D).
        bottom: Number of elements to pad on the bottom (axis=0 for 2D).
        mode: Padding mode ('constant', 'edge', 'reflect', 'wrap').
        constant_value: Value to use for constant padding.
        
    Returns:
        Padded array with same type as input.
        
    Raises:
        ValueError: If padding values are negative.
        TypeError: If array type is not supported.
    """
    assert all(pad >= 0 for pad in [left, right, top, bottom]), 'All padding values must be non-negative'
    
    if all(pad == 0 for pad in [left, right, top, bottom]):
        return array
    
    if isinstance(array, np.ndarray):
        if len(array.shape) == 1:
            # For 1D arrays, use left/right as start/end padding
            pad_width = [(left, right)]
        elif len(array.shape) == 2:
            # For 2D arrays: axis 0 is top/bottom, axis 1 is left/right
            pad_width = [(top, bottom), (left, right)]
        else:
            # For higher dimensions, pad only the last two dimensions
            pad_width = [(0, 0) for _ in range(len(array.shape) - 2)]
            pad_width.extend([(top, bottom), (left, right)])
        
        return np.pad(array, pad_width, mode=mode, constant_values=constant_value)
    
    elif torch is not None and isinstance(array, torch.Tensor):
        # PyTorch padding format: (pad_left, pad_right, pad_top, pad_bottom, ...)
        # Padding is specified from the last dimension to the first
        if len(array.shape) == 1:
            pad_spec = [left, right]
        elif len(array.shape) == 2:
            pad_spec = [left, right, top, bottom]
        else:
            # For higher dimensions, pad only the last two dimensions
            pad_spec = [0] * (2 * (len(array.shape) - 2))
            pad_spec.extend([left, right, top, bottom])
        
        if mode == 'constant':
            return torch.nn.functional.pad(array, pad_spec, mode='constant', value=constant_value)
        else:
            return torch.nn.functional.pad(array, pad_spec, mode=mode)
    
    else:
        raise TypeError(f'Unsupported array type: {type(array)}')

def trim_array(
    array: Union[np.ndarray, torch.Tensor],
    left: int = 0,
    right: int = 0,
    top: int = 0,
    bottom: int = 0
) -> Union[np.ndarray, torch.Tensor]:
    """Trim array by removing specified number of elements from each side.
    
    Args:
        array: Input array to trim.
        left: Number of elements to remove from the left (axis=1 for 2D).
        right: Number of elements to remove from the right (axis=1 for 2D).
        top: Number of elements to remove from the top (axis=0 for 2D).
        bottom: Number of elements to remove from the bottom (axis=0 for 2D).
        
    Returns:
        Trimmed array with same type as input.
        
    Raises:
        ValueError: If trim values are negative or exceed array dimensions.
    """
    assert all(trim >= 0 for trim in [left, right, top, bottom]), 'All trim values must be non-negative'
    
    if all(trim == 0 for trim in [left, right, top, bottom]):
        return array
    
    if len(array.shape) == 1:
        # For 1D arrays, use left/right as start/end trimming
        assert left + right < array.shape[0], f'Total trim ({left + right}) exceeds array length ({array.shape[0]})'
        end_idx = array.shape[0] - right if right > 0 else array.shape[0]
        return array[left:end_idx]
    
    elif len(array.shape) == 2:
        # For 2D arrays: axis 0 is top/bottom, axis 1 is left/right
        assert top + bottom < array.shape[0], f'Vertical trim ({top + bottom}) exceeds array height ({array.shape[0]})'
        assert left + right < array.shape[1], f'Horizontal trim ({left + right}) exceeds array width ({array.shape[1]})'
        
        row_end = array.shape[0] - bottom if bottom > 0 else array.shape[0]
        col_end = array.shape[1] - right if right > 0 else array.shape[1]
        
        return array[top:row_end, left:col_end]
    
    else:
        # For higher dimensions, trim only the last two dimensions
        assert top + bottom < array.shape[-2], f'Vertical trim ({top + bottom}) exceeds array height ({array.shape[-2]})'
        assert left + right < array.shape[-1], f'Horizontal trim ({left + right}) exceeds array width ({array.shape[-1]})'
        
        # Create slice objects for all dimensions
        slices = [slice(None)] * (len(array.shape) - 2)
        
        # Add slices for the last two dimensions
        row_end = array.shape[-2] - bottom if bottom > 0 else array.shape[-2]
        col_end = array.shape[-1] - right if right > 0 else array.shape[-1]
        
        slices.append(slice(top, row_end))
        slices.append(slice(left, col_end))
        
        return array[tuple(slices)]
    
    

# ---------- Decorators and utility functions ----------
