import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock

# Import optional dependencies only if available
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    np = None
    NUMPY_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    Image = None
    PIL_AVAILABLE = False


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_torch_device():
    """Mock torch device for testing."""
    if TORCH_AVAILABLE:
        return Mock(spec=torch.device)
    else:
        return Mock()


@pytest.fixture
def sample_image():
    """Create a sample PIL Image for testing."""
    if not PIL_AVAILABLE:
        pytest.skip("PIL not available")
    return Image.new('RGB', (512, 512), color='red')


@pytest.fixture
def sample_tensor():
    """Create a sample torch tensor for testing."""
    if not TORCH_AVAILABLE:
        pytest.skip("Torch not available")
    return torch.randn(1, 3, 512, 512)


@pytest.fixture
def sample_numpy_array():
    """Create a sample numpy array for testing."""
    if not NUMPY_AVAILABLE:
        pytest.skip("NumPy not available")
    return np.random.randn(512, 512, 3).astype(np.float32)


@pytest.fixture
def mock_transformers_model():
    """Mock transformers model for testing."""
    model = MagicMock()
    model.config = MagicMock()
    model.config.hidden_size = 768
    model.config.num_attention_heads = 12
    model.forward.return_value = MagicMock()
    return model


@pytest.fixture
def mock_diffusers_pipeline():
    """Mock diffusers pipeline for testing."""
    pipeline = MagicMock()
    if TORCH_AVAILABLE:
        pipeline.device = torch.device('cpu')
        pipeline.dtype = torch.float32
    else:
        pipeline.device = Mock()
        pipeline.dtype = Mock()
    pipeline.scheduler = MagicMock()
    pipeline.unet = MagicMock()
    pipeline.vae = MagicMock()
    pipeline.text_encoder = MagicMock()
    pipeline.tokenizer = MagicMock()
    return pipeline


@pytest.fixture
def mock_comfyui_node_config():
    """Mock ComfyUI node configuration for testing."""
    return {
        'input': {
            'required': {
                'model': ('MODEL',),
                'positive': ('CONDITIONING',),
                'negative': ('CONDITIONING',),
                'latent_image': ('LATENT',),
                'seed': ('INT', {'default': 0, 'min': 0, 'max': 0xffffffffffffffff}),
                'steps': ('INT', {'default': 20, 'min': 1, 'max': 10000}),
                'cfg': ('FLOAT', {'default': 8.0, 'min': 0.0, 'max': 100.0}),
                'sampler_name': ('STRING', {'default': 'euler'}),
                'scheduler': ('STRING', {'default': 'normal'}),
                'denoise': ('FLOAT', {'default': 1.0, 'min': 0.0, 'max': 1.0}),
            }
        },
        'output': ('LATENT',),
        'function': 'sample',
        'category': 'sampling'
    }


@pytest.fixture
def mock_latent_image():
    """Mock ComfyUI latent image structure for testing."""
    if not TORCH_AVAILABLE:
        pytest.skip("Torch not available")
    return {
        'samples': torch.randn(1, 4, 64, 64)
    }


@pytest.fixture
def mock_conditioning():
    """Mock ComfyUI conditioning for testing."""
    if not TORCH_AVAILABLE:
        pytest.skip("Torch not available")
    return [[torch.randn(77, 768), {'pooled_output': torch.randn(768)}]]


@pytest.fixture
def sample_prompt():
    """Sample text prompt for testing."""
    return "A beautiful landscape with mountains and trees"


@pytest.fixture
def sample_negative_prompt():
    """Sample negative prompt for testing."""
    return "blurry, low quality, distorted"


@pytest.fixture
def mock_huggingface_hub():
    """Mock Hugging Face Hub functions for testing."""
    with pytest.MonkeyPatch.context() as m:
        mock_snapshot = MagicMock()
        mock_snapshot.return_value = "/tmp/mock_model_path"
        m.setattr("huggingface_hub.snapshot_download", mock_snapshot)
        
        mock_hf_api = MagicMock()
        m.setattr("huggingface_hub.HfApi", mock_hf_api)
        
        yield {
            'snapshot_download': mock_snapshot,
            'HfApi': mock_hf_api
        }


@pytest.fixture
def mock_safetensors():
    """Mock safetensors loading for testing."""
    with pytest.MonkeyPatch.context() as m:
        mock_load = MagicMock()
        if TORCH_AVAILABLE:
            mock_load.return_value = {'test_tensor': torch.randn(10, 10)}
        else:
            mock_load.return_value = {'test_tensor': Mock()}
        m.setattr("safetensors.torch.load_file", mock_load)
        yield mock_load


@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch):
    """Setup common test environment variables and patches."""
    # Mock torch.cuda.is_available() to return False for consistent testing
    if TORCH_AVAILABLE:
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)
        # Set deterministic behavior for reproducible tests
        torch.manual_seed(42)
    
    if NUMPY_AVAILABLE:
        np.random.seed(42)


@pytest.fixture
def capture_logs(caplog):
    """Fixture to capture and return logs for testing."""
    return caplog