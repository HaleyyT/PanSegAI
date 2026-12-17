"""Automatically loaded only when this directory is added to PYTHONPATH."""
import os
import socket
import sys

if os.environ.get('PANSEGAI_OFFLINE') == '1':
    def deny_network(event, args):
        # nnU-Net's multiprocessing manager uses a local filesystem socket.
        # Permit that IPC without enabling IPv4/IPv6 or DNS connections.
        if event in {'socket.connect', 'socket.sendto'}:
            unix_family = getattr(socket, 'AF_UNIX', None)
            if unix_family is not None and args[0].family == unix_family:
                return
        if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'}:
            raise PermissionError('PanSegAI offline demo: Python network access is disabled.')
    sys.addaudithook(deny_network)
    os.environ['PANSEGAI_OFFLINE_GUARD_ACTIVE'] = '1'
