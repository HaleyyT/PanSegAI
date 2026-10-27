"""Automatically loaded only when this directory is added to PYTHONPATH."""
import os
import sys

if os.environ.get('PANSEGAI_OFFLINE') == '1':
    def deny_network(event, args):
        if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'}:
            raise PermissionError('PanSegAI offline demo: Python network access is disabled.')
    sys.addaudithook(deny_network)
    os.environ['PANSEGAI_OFFLINE_GUARD_ACTIVE'] = '1'
