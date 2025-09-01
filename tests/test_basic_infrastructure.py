"""
Basic infrastructure validation tests.
These tests verify the testing setup without importing main project modules.
"""
import sys
from pathlib import Path


def test_python_version():
    """Test that Python version is supported."""
    assert sys.version_info >= (3, 8), "Python 3.8+ is required"


def test_project_structure():
    """Test that required project files exist."""
    project_root = Path(__file__).parent.parent
    
    # Check configuration files
    assert (project_root / "pyproject.toml").exists(), "pyproject.toml should exist"
    assert (project_root / "requirements.txt").exists(), "requirements.txt should exist"
    
    # Check test structure
    tests_dir = project_root / "tests"
    assert tests_dir.exists(), "tests directory should exist"
    assert (tests_dir / "__init__.py").exists(), "tests/__init__.py should exist"
    assert (tests_dir / "unit").exists(), "tests/unit directory should exist"
    assert (tests_dir / "integration").exists(), "tests/integration directory should exist"


def test_pytest_markers_basic():
    """Test that we can use basic pytest functionality."""
    import pytest
    
    # This should work without issues
    assert True


def test_pathlib_functionality():
    """Test that pathlib works correctly."""
    current_file = Path(__file__)
    assert current_file.exists()
    assert current_file.is_file()
    assert current_file.suffix == '.py'


def test_temp_directory_creation():
    """Test that we can create temporary directories."""
    import tempfile
    import shutil
    
    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir)
    
    try:
        assert temp_path.exists()
        assert temp_path.is_dir()
        
        # Create a test file
        test_file = temp_path / "test.txt"
        test_file.write_text("test content")
        assert test_file.exists()
        assert test_file.read_text() == "test content"
        
    finally:
        shutil.rmtree(temp_dir)


def test_unittest_mock():
    """Test that unittest.mock is working."""
    from unittest.mock import Mock, MagicMock
    
    mock_obj = Mock()
    mock_obj.method.return_value = "test"
    assert mock_obj.method() == "test"
    
    magic_mock = MagicMock()
    magic_mock.attribute = "value"
    assert magic_mock.attribute == "value"