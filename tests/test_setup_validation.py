import pytest
import sys
from pathlib import Path


def test_python_version():
    """Test that Python version is supported."""
    assert sys.version_info >= (3, 8), "Python 3.8+ is required"


def test_project_structure():
    """Test that required project files and directories exist."""
    project_root = Path(__file__).parent.parent
    
    # Check main package files exist
    assert (project_root / "hi_diffusers").exists(), "hi_diffusers package should exist"
    assert (project_root / "hidreamsampler.py").exists(), "hidreamsampler.py should exist"
    assert (project_root / "__init__.py").exists(), "__init__.py should exist"
    assert (project_root / "pyproject.toml").exists(), "pyproject.toml should exist"
    
    # Check test structure
    tests_dir = project_root / "tests"
    assert tests_dir.exists(), "tests directory should exist"
    assert (tests_dir / "__init__.py").exists(), "tests/__init__.py should exist"
    assert (tests_dir / "conftest.py").exists(), "tests/conftest.py should exist"
    assert (tests_dir / "unit").exists(), "tests/unit directory should exist"
    assert (tests_dir / "integration").exists(), "tests/integration directory should exist"


def test_imports():
    """Test that main modules can be imported."""
    # Skip import tests since they require ComfyUI dependencies
    # This is expected for a ComfyUI plugin when tested in isolation
    pytest.skip("Import tests skipped - requires ComfyUI runtime environment")


def test_pytest_markers():
    """Test that custom pytest markers are properly configured."""
    # This test verifies that our custom markers are recognized
    # The actual marker validation happens through pytest's strict-markers setting
    pass


@pytest.mark.unit
def test_unit_marker():
    """Test that unit marker works."""
    assert True


@pytest.mark.integration
def test_integration_marker():
    """Test that integration marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works."""
    assert True


def test_fixtures_available(temp_dir, sample_image, sample_tensor):
    """Test that common fixtures are available and working."""
    # Test temp_dir fixture
    assert temp_dir.exists()
    assert temp_dir.is_dir()
    
    # Test sample_image fixture
    assert sample_image.size == (512, 512)
    assert sample_image.mode == 'RGB'
    
    # Test sample_tensor fixture  
    assert sample_tensor.shape == (1, 3, 512, 512)


def test_mock_fixtures(mock_torch_device, mock_transformers_model, mock_diffusers_pipeline):
    """Test that mock fixtures are properly configured."""
    # Test mock device
    assert mock_torch_device is not None
    
    # Test mock transformers model
    assert mock_transformers_model.config.hidden_size == 768
    assert mock_transformers_model.config.num_attention_heads == 12
    
    # Test mock diffusers pipeline
    assert mock_diffusers_pipeline.device is not None
    assert mock_diffusers_pipeline.scheduler is not None
    assert mock_diffusers_pipeline.unet is not None