import logging

from upgrade_assistant.api.app import create_app

logging.basicConfig(level=logging.INFO)
app = create_app()