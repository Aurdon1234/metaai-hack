"""FastAPI server entry point for the Protein Binding Site Design Environment."""

try:
    from openenv.core.env_server.http_server import create_app
except ImportError:
    from openenv.core.env_server import create_fastapi_app as create_app

try:
    from models import ProteinAction, ProteinObservation
    from .environment import ProteinBindingEnvironment
except ImportError:
    from ..models import ProteinAction, ProteinObservation
    from .environment import ProteinBindingEnvironment


try:
    app = create_app(
        ProteinBindingEnvironment,
        ProteinAction,
        ProteinObservation,
        env_name="protein_binding_env",
        max_concurrent_envs=1,
    )
except TypeError:
    app = create_app(ProteinBindingEnvironment, ProteinAction, ProteinObservation)


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)
