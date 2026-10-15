"""Bounded read-only live-log snapshot through the installed official Kaggle SDK.

Run with Kaggle CLI's Python environment, which already has authorised auth.
No credentials, stream URLs or private HTTP headers are printed.
"""
import argparse
from collections import deque
from functools import partial
import json
import time
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("slug")
a = p.parse_args()
api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as client:
    request = ApiGetKernelSessionLogsStreamRequest()
    request.user_name, request.kernel_slug = a.slug.split("/")
    request.wait_for_logs_url_seconds = 1
    # Bound connect and idle-read time; do not wait for an hours-long EOF.
    http = client.http_client()
    http._init_session()
    http._session.send = partial(http._session.send, timeout=(20, 5))
    response = client.kernels.kernels_api_client.get_kernel_session_logs_stream(request)
    tail = deque(maxlen=25)
    start = time.monotonic()
    try:
        for line in response.iter_lines(chunk_size=1, decode_unicode=True):
            if line:
                tail.append(line)
            if time.monotonic() - start > 20:
                break
    except Exception as error:
        print("Snapshot ended:", type(error).__name__)
    finally:
        response.close()
    print("\n".join(tail))
