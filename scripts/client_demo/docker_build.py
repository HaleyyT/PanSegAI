"""Build public source-only images without invoking desktop credential helpers.

This does not log in/out or edit Docker settings. Private registries and remote
Docker daemons are intentionally unsupported by this isolated public build path.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def local_endpoint(env):
    endpoint = env.get('DOCKER_HOST')
    if not endpoint:
        endpoint = subprocess.run(['docker', 'context', 'inspect', '--format', '{{.Endpoints.docker.Host}}'],
                                  check=True, capture_output=True, text=True, timeout=15).stdout.strip()
    if not endpoint.startswith(('unix://', 'npipe://')):
        raise ValueError('Public QA build needs a local Docker Desktop/Engine socket; remote/TLS settings are not changed.')
    return endpoint


def public_build(context, tag, *, timeout=600):
    if not tag.startswith('pansegai-qa:') or any(c.isspace() for c in tag):
        raise ValueError('Use a local pansegai-qa:<name> image tag.')
    context = context.expanduser().resolve()
    if not (context / 'Dockerfile').is_file() or not (context / '.dockerignore').is_file():
        raise ValueError('Choose the software folder with Dockerfile and the allowlisted .dockerignore.')
    env = os.environ.copy()
    endpoint = local_endpoint(env)
    env.pop('DOCKER_CONTEXT', None)
    env['DOCKER_BUILDKIT'] = '1'
    # Keep official plugin discovery when Docker Desktop installs plugins in
    # ~/.docker. Do not copy auths, credsStore, credHelpers or other user config.
    directories = [Path.home() / '.docker/cli-plugins',
                   Path('/Applications/Docker.app/Contents/Resources/cli-plugins'),
                   Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'Docker/Docker/resources/cli-plugins']
    with TemporaryDirectory(prefix='pansegai-public-docker-') as directory:
        config = {'auths': {}, 'cliPluginsExtraDirs': [str(p) for p in directories if p.is_dir()]}
        (Path(directory) / 'config.json').write_text(json.dumps(config))
        command = ['docker', '--config', directory, '--host', endpoint, 'build', '--progress=plain',
                   '--target', 'software-smoke', '-t', tag, str(context)]
        print('Public build: isolated anonymous config, local daemon, original Docker credentials/settings unchanged.', flush=True)
        subprocess.run(command, env=env, check=True, timeout=timeout)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--tag', required=True)
    p.add_argument('--timeout', type=int, default=600)
    args = p.parse_args(argv)
    if args.timeout <= 0:
        p.error('Timeout must be positive.')
    try:
        public_build(args.context, args.tag, timeout=args.timeout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        p.exit(1, 'Public Docker build failed: ' + str(exc) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
