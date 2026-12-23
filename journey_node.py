"""One-use lab endpoint, a bounded partial response, and independent receiver readback."""
from hashlib import sha256
from http.client import IncompleteRead
from http.server import ThreadingHTTPServer
import json
import sys

from checkpoint_client import DB
from delivery_book import initialize, expect, save, recover
from site_guard import Handler, setup, STATE
from site_path import receive


class Once(Handler):
    def respond(self,code,data):
        if code==200 and self.server.interrupt:
            self.server.interrupt = False
            self.send_response(code)
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data[:4096])
            self.close_connection = True
            return
        super().respond(code,data)


def download(step,tracking,source,target,key):
    try:
        status,body = receive(source,target,key)
    except IncompleteRead as exc:
        status,body = 0,exc.partial
    if status==200:
        save(DB,step,tracking,body)
    if status in (200,0):
        again,extra = receive(source,target,key)
        if again!=409 or extra:
            raise ValueError("consumed permit was reusable")
    else:
        again = None
    return dict(status=status,size=len(body),object=sha256(body).hexdigest(),
                repeat=again,orders=recover(DB))


if __name__=="__main__":
    if sys.argv[1]=="serve":
        setup(STATE)
        with ThreadingHTTPServer(("0.0.0.0",8081),Once) as service:
            service.interrupt = sys.argv[2]=="interrupt"
            service.serve_forever()
    elif sys.argv[1]=="init":
        initialize(DB,"/tmp/unused-invoice.db")
        for row in json.load(sys.stdin):
            expect(DB,row["step"],row["name"],row["digest"],row["size"])
    elif sys.argv[1]=="read":
        print(json.dumps(download(**json.load(sys.stdin))))
