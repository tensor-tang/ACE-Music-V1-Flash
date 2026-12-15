"""Expose a loopback ACE Music service on a chosen network port.

Requires aiohttp (included in the inference environment). Forward the service's
own web files and preserve streaming, ranges, Host and Origin headers.
"""

import argparse
import asyncio
import signal


def main():
    from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar, TCPConnector, web
    from multidict import CIMultiDict
    from yarl import URL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--upstream", default="http://127.0.0.1:18080")
    args = parser.parse_args()
    upstream = URL(args.upstream)
    if upstream.scheme != "http" or upstream.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("--upstream must be an HTTP loopback address")

    def headers(values):
        excluded = {
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailer",
            "transfer-encoding",
            "upgrade",
            "proxy-connection",
        }
        excluded.update(value.strip().lower() for value in values.get("Connection", "").split(","))
        return CIMultiDict((key, value) for key, value in values.items() if key.lower() not in excluded)

    async def application():
        app = web.Application(client_max_size=300_000_000)
        stopped = asyncio.Event()
        for signum in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(signum, stopped.set)
        async with ClientSession(
            timeout=ClientTimeout(total=None, sock_connect=10),
            connector=TCPConnector(limit=0),
            cookie_jar=DummyCookieJar(),
            auto_decompress=False,
            skip_auto_headers={"Accept-Encoding"},
        ) as client:

            async def forward(request):
                url = URL(str(upstream).rstrip("/") + request.raw_path, encoded=True)
                try:
                    async with client.request(
                        request.method,
                        url,
                        headers=headers(request.headers),
                        data=request.content if request.can_read_body else None,
                        allow_redirects=False,
                    ) as response:
                        output = web.StreamResponse(status=response.status, headers=headers(response.headers))
                        await output.prepare(request)
                        async for chunk in response.content.iter_any():
                            await output.write(chunk)
                        await output.write_eof()
                        return output
                except ClientError as error:
                    raise web.HTTPBadGateway(text="ACE Music upstream is unavailable") from error

            # Keep the session alive for the application's entire lifetime.
            app.router.add_route("*", "/{path:.*}", forward)
            runner = web.AppRunner(app, access_log=None, shutdown_timeout=2)
            await runner.setup()
            try:
                await web.TCPSite(runner, args.listen, args.port).start()
                print(f"Listening on {args.listen}:{args.port} -> {upstream}", flush=True)
                await stopped.wait()
            finally:
                await runner.cleanup()

    try:
        asyncio.run(application())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
