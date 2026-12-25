from unittest.mock import patch

from exdark.modeling.utils import setup_environment


@patch("exdark.modeling.utils.load_dotenv")
@patch("exdark.modeling.utils.L.seed_everything")
def test_zero_seed_is_not_ignored(mock_seed_everything, mock_load_dotenv):
    setup_environment(0)

    mock_seed_everything.assert_called_once_with(0, workers=True)
    mock_load_dotenv.assert_called_once_with()
