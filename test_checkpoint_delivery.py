from http.client import HTTPException, HTTPResponse, IncompleteRead
from io import BytesIO
import unittest

from site_path import read_object, MAX_OBJECT


class Response:
    def __init__(self,headers,body):
        self.raw = BytesIO(b"HTTP/1.1 200 OK\r\n"+headers+b"\r\n\r\n"+body)

    def makefile(self,*args):
        return self.raw


def receive(headers,body):
    with HTTPResponse(Response(headers,body)) as res:
        res.begin()
        return read_object(res)


class LengthTest(unittest.TestCase):
    def test_real_checkpoint_size_class(self):
        data = b"x"*136096
        self.assertEqual(receive(b"Content-Length: 136096",data),data)
        with self.assertRaises(IncompleteRead):
            receive(b"Content-Length: 136096",data[:100000])

    def test_unknown_ambiguous_and_over_limit(self):
        for header in (b"Connection: close",b"Content-Length: -1",
                       b"Content-Length: 1\r\nContent-Length: 1",
                       b"Content-Length: 1\r\nTransfer-Encoding: chunked",
                       f"Content-Length: {MAX_OBJECT+1}".encode()):
            with self.assertRaises(HTTPException) as failure:
                receive(header,b"x")
            self.assertNotIsInstance(failure.exception,IncompleteRead)
