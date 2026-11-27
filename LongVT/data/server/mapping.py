from .base_server import BaseServer

SERVER_MAPPING = {}


def register_server(name: str):
    def decorator(server_class):
        SERVER_MAPPING[name] = server_class
        return server_class

    return decorator


def get_server(name: str) -> BaseServer:
    return SERVER_MAPPING[name]
