"""Start Data Formulator with TrustLayer added:  python -m trustlayer"""
from data_formulator import app as df_app

from .web import bp

df_app.app.register_blueprint(bp)
print("TrustLayer page: add /trust to the Data Formulator address, e.g. http://localhost:5567/trust")
df_app.run_app()
