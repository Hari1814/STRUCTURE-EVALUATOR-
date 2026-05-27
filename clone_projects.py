"""
clone_projects.py
==================
Auto-clones 149 verified, pre-labeled GitHub projects from dataset_v1.xlsx
Covers all 3 labels evenly: ~52 Underengineered, ~50 Balanced, ~47 Overengineered

Run: python clone_projects.py
Then: python main.py
Then: python train_model.py
"""

import subprocess
import pathlib

# ══════════════════════════════════════════════════════════════════
#  ALL 149 REPOS from dataset_v1.xlsx — pre-labeled by your team
# ══════════════════════════════════════════════════════════════════
REPOS = [

    # ── UNDERENGINEERED (52) ──
    ("https://github.com/dbarnett/python-helloworld.git", "python-helloworld"),
    ("https://github.com/coslynx/python-hello-world-tutorial.git", "python-hello-world-tutorial"),
    ("https://github.com/lucianopereira86/Python-HelloWorld.git", "python-helloworld-2"),
    ("https://github.com/kennethreitz/samplemod.git", "samplemod"),
    ("https://github.com/miguelgrinberg/microblog.git", "microblog"),
    ("https://github.com/jpadilla/pyjwt.git", "pyjwt"),
    ("https://github.com/joeyespo/grip.git", "grip"),
    ("https://github.com/asweigart/pyautogui.git", "pyautogui"),
    ("https://github.com/chris1610/pbpython.git", "pbpython"),
    ("https://github.com/sivel/speedtest-cli.git", "speedtest-cli"),
    ("https://github.com/nvbn/thefuck.git", "thefuck"),
    ("https://github.com/pahen/madge.git", "madge"),
    ("https://github.com/realpython/python-guide.git", "python-guide"),
    ("https://github.com/jakevdp/WhirlwindTourOfPython.git", "whirlwindtourofpython"),
    ("https://github.com/pallets/itsdangerous.git", "itsdangerous"),
    ("https://github.com/tiangolo/full-stack-fastapi-postgresql.git", "full-stack-fastapi-postgresql"),
    ("https://github.com/donnemartin/system-design-primer.git", "system-design-primer"),
    ("https://github.com/vinta/awesome-python.git", "awesome-python"),
    ("https://github.com/TheAlgorithms/Python.git", "python"),
    ("https://github.com/trekhleb/javascript-algorithms.git", "javascript-algorithms"),
    ("https://github.com/psf/black.git", "black"),
    ("https://github.com/pallets/click.git", "click"),
    ("https://github.com/pyca/cryptography.git", "cryptography"),
    ("https://github.com/encode/databases.git", "databases"),
    ("https://github.com/encode/orm.git", "orm"),
    ("https://github.com/urllib3/urllib3.git", "urllib3"),
    ("https://github.com/pydantic/pydantic.git", "pydantic"),
    ("https://github.com/encode/httpcore.git", "httpcore"),
    ("https://github.com/tqdm/tqdm.git", "tqdm"),
    ("https://github.com/fastapi-users/fastapi-users.git", "fastapi-users"),
    ("https://github.com/pydata/xarray.git", "xarray"),
    ("https://github.com/python/cpython.git", "cpython"),
    ("https://github.com/tensorflow/tensorflow.git", "tensorflow"),
    ("https://github.com/apache/spark.git", "spark"),
    ("https://github.com/apache/kafka.git", "kafka"),
    ("https://github.com/apache/airflow.git", "airflow"),
    ("https://github.com/hashicorp/terraform.git", "terraform"),
    ("https://github.com/kubernetes/kubernetes.git", "kubernetes"),
    ("https://github.com/ansible/ansible.git", "ansible"),
    ("https://github.com/home-assistant/core.git", "core"),
    ("https://github.com/microsoft/vscode.git", "vscode"),
    ("https://github.com/apple/swift.git", "swift"),
    ("https://github.com/golang/go.git", "go"),
    ("https://github.com/rust-lang/rust.git", "rust"),
    ("https://github.com/torvalds/linux.git", "linux"),
    ("https://github.com/tiangolo/fastapi.git", "fastapi-2"),
    ("https://github.com/encode/requests-async.git", "requests-async"),
    ("https://github.com/jax-ml/jax.git", "jax-2"),
    ("https://github.com/google-research/bert.git", "bert"),
    ("https://github.com/apache/hive.git", "hive"),
    ("https://github.com/apache/ignite.git", "ignite"),
    ("https://github.com/elastic/apm-server.git", "apm-server"),

    # ── BALANCED (50) ──
    ("https://github.com/pallets/flask.git", "flask"),
    ("https://github.com/psf/requests.git", "requests"),
    ("https://github.com/sqlalchemy/sqlalchemy.git", "sqlalchemy"),
    ("https://github.com/plotly/plotly.py.git", "plotly-py"),
    ("https://github.com/pytest-dev/pytest.git", "pytest"),
    ("https://github.com/httpie/httpie.git", "httpie"),
    ("https://github.com/redis/redis-py.git", "redis-py"),
    ("https://github.com/celery/celery.git", "celery"),
    ("https://github.com/scrapy/scrapy.git", "scrapy"),
    ("https://github.com/python-poetry/poetry.git", "poetry"),
    ("https://github.com/mitsuhiko/werkzeug.git", "werkzeug"),
    ("https://github.com/encode/httpx.git", "httpx"),
    ("https://github.com/pallets/jinja.git", "jinja"),
    ("https://github.com/ClickHouse/clickhouse-connect.git", "clickhouse-connect"),
    ("https://github.com/tiangolo/uvicorn-gunicorn-fastapi-docker.git", "uvicorn-gunicorn-fastapi-docker"),
    ("https://github.com/encode/uvicorn.git", "uvicorn"),
    ("https://github.com/encode/starlette.git", "starlette"),
    ("https://github.com/django/django.git", "django"),
    ("https://github.com/numpy/numpy.git", "numpy"),
    ("https://github.com/pandas-dev/pandas.git", "pandas"),
    ("https://github.com/scikit-learn/scikit-learn.git", "scikit-learn"),
    ("https://github.com/fastapi/fastapi.git", "fastapi"),
    ("https://github.com/bokeh/bokeh.git", "bokeh"),
    ("https://github.com/psycopg/psycopg.git", "psycopg"),
    ("https://github.com/arrow-py/arrow.git", "arrow"),
    ("https://github.com/pyinstaller/pyinstaller.git", "pyinstaller"),
    ("https://github.com/alembic/alembic.git", "alembic"),
    ("https://github.com/pydata/pandas-datareader.git", "pandas-datareader"),
    ("https://github.com/conda/conda.git", "conda"),
    ("https://github.com/google/jax.git", "jax"),
    ("https://github.com/google/or-tools.git", "or-tools"),
    ("https://github.com/facebook/prophet.git", "prophet"),
    ("https://github.com/optuna/optuna.git", "optuna"),
    ("https://github.com/ray-project/ray.git", "ray"),
    ("https://github.com/prefecthq/prefect.git", "prefect"),
    ("https://github.com/dask/dask.git", "dask"),
    ("https://github.com/keras-team/keras.git", "keras"),
    ("https://github.com/apache/arrow.git", "arrow-2"),
    ("https://github.com/apache/superset.git", "superset"),
    ("https://github.com/apache/cassandra.git", "cassandra"),
    ("https://github.com/apache/hbase.git", "hbase"),
    ("https://github.com/apache/zookeeper.git", "zookeeper"),
    ("https://github.com/docker/compose.git", "compose"),
    ("https://github.com/docker/cli.git", "cli"),
    ("https://github.com/prometheus/prometheus.git", "prometheus"),
    ("https://github.com/grafana/grafana.git", "grafana"),
    ("https://github.com/yaml/pyyaml.git", "pyyaml"),
    ("https://github.com/sqlalchemy/alembic.git", "alembic-2"),
    ("https://github.com/microsoft/LightGBM.git", "lightgbm"),
    ("https://github.com/dmlc/xgboost.git", "xgboost"),

    # ── OVERENGINEERED (47) ──
    ("https://github.com/angular/angular.git", "angular"),
    ("https://github.com/facebook/react.git", "react"),
    ("https://github.com/electron/electron.git", "electron"),
    ("https://github.com/laravel/laravel.git", "laravel"),
    ("https://github.com/flutter/flutter.git", "flutter"),
    ("https://github.com/vercel/next.js.git", "next-js"),
    ("https://github.com/expressjs/express.git", "express"),
    ("https://github.com/nestjs/nest.git", "nest"),
    ("https://github.com/vuejs/vue.git", "vue"),
    ("https://github.com/vuejs/core.git", "core-2"),
    ("https://github.com/sveltejs/svelte.git", "svelte"),
    ("https://github.com/remix-run/remix.git", "remix"),
    ("https://github.com/nuxt/nuxt.git", "nuxt"),
    ("https://github.com/ionic-team/ionic-framework.git", "ionic-framework"),
    ("https://github.com/meteor/meteor.git", "meteor"),
    ("https://github.com/backstage/backstage.git", "backstage"),
    ("https://github.com/redwoodjs/redwood.git", "redwood"),
    ("https://github.com/storybookjs/storybook.git", "storybook"),
    ("https://github.com/webpack/webpack.git", "webpack"),
    ("https://github.com/rollup/rollup.git", "rollup"),
    ("https://github.com/vitejs/vite.git", "vite"),
    ("https://github.com/babel/babel.git", "babel"),
    ("https://github.com/facebook/jest.git", "jest"),
    ("https://github.com/mochajs/mocha.git", "mocha"),
    ("https://github.com/cypress-io/cypress.git", "cypress"),
    ("https://github.com/puppeteer/puppeteer.git", "puppeteer"),
    ("https://github.com/elastic/logstash.git", "logstash"),
    ("https://github.com/apache/beam.git", "beam"),
    ("https://github.com/apache/pulsar.git", "pulsar"),
    ("https://github.com/kubeflow/kubeflow.git", "kubeflow"),
    ("https://github.com/istio/istio.git", "istio"),
    ("https://github.com/envoyproxy/envoy.git", "envoy"),
    ("https://github.com/linkerd/linkerd2.git", "linkerd2"),
    ("https://github.com/open-telemetry/opentelemetry-collector.git", "opentelemetry-collector"),
    ("https://github.com/hashicorp/vault.git", "vault"),
    ("https://github.com/hashicorp/consul.git", "consul"),
    ("https://github.com/hashicorp/nomad.git", "nomad"),
    ("https://github.com/argoproj/argo-cd.git", "argo-cd"),
    ("https://github.com/argoproj/argo-workflows.git", "argo-workflows"),
    ("https://github.com/elastic/beats.git", "beats"),
    ("https://github.com/kedacore/keda.git", "keda"),
    ("https://github.com/open-policy-agent/opa.git", "opa"),
    ("https://github.com/temporalio/temporal.git", "temporal"),
    ("https://github.com/pulumi/pulumi.git", "pulumi"),
    ("https://github.com/gatsbyjs/gatsby-starter-default.git", "gatsby-starter-default"),
    ("https://github.com/microsoft/playwright.git", "playwright"),
    ("https://github.com/apache/druid.git", "druid"),

]


def clone_all():
    print("=" * 65)
    print("  CLONING 149 LABELED GITHUB PROJECTS")
    print("=" * 65)
    print(f"  Total : {len(REPOS)}")
    print()

    success, skipped, failed = [], [], []

    for i, (url, folder) in enumerate(REPOS, 1):
        target = pathlib.Path(folder)
        if target.exists():
            print(f"  [{i:03d}/{len(REPOS)}]  Already exists — {folder}")
            skipped.append(folder)
            continue
        print(f"  [{i:03d}/{len(REPOS)}]  Cloning  {folder} ...")
        try:
            result = subprocess.run(
                ["git", "clone", "--depth=1", url, folder],
                capture_output=True, text=True, timeout=90
            )
            if result.returncode == 0:
                print(f"           Done!")
                success.append(folder)
            else:
                print(f"           FAILED: {result.stderr.strip()[:80]}")
                failed.append(folder)
        except subprocess.TimeoutExpired:
            print(f"           Timed out")
            failed.append(folder)
        except FileNotFoundError:
            print("  ERROR: git not found! Install from https://git-scm.com/")
            return

    print()
    print("=" * 65)
    print("  CLONE SUMMARY")
    print("=" * 65)
    print(f"  Cloned  : {len(success)}")
    print(f"  Skipped : {len(skipped)} (already existed)")
    print(f"  Failed  : {len(failed)}")
    if failed:
        print(f"  Failed repos:")
        for f in failed: print(f"    -> {f}")
    print()
    print("  NEXT: python main.py   -> scans all and builds CSV")
    print("  THEN: python train_model.py  -> trains the ML model")
    print("=" * 65)


if __name__ == "__main__":
    clone_all()