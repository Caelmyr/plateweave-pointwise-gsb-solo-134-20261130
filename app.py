"""Run the local PlateWeave press bench."""

import os

from plateweave.webapp import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host=os.environ.get("BIND_ADDRESS", "0.0.0.0"),
            port=int(os.environ.get("PORT", "8080")), threaded=True)
