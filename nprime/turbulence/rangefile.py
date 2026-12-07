import io, requests, os
class RangeFile(io.RawIOBase):
    def __init__(self, url, block=1<<20):
        self.url=url; self.s=requests.Session(); self.s.verify=os.path.expanduser('~/.ccr/ca-bundle.crt')
        for att in range(30):
            try:
                r=self.s.head(url, timeout=60); break
            except Exception:
                import time; time.sleep(min(30,2*(att+1)))
        self.size=int(r.headers['Content-Length']); self.pos=0; self.block=block; self.cache={}; self.nreq=0; self.nbytes=0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence==0 else (self.pos+off if whence==1 else self.size+off); return self.pos
    def _blk(self, b):
        if b not in self.cache:
            a=b*self.block; e=min(self.size, a+self.block)-1
            for att in range(30):
                try:
                    r=self.s.get(self.url, headers={'Range':f'bytes={a}-{e}'}, timeout=60); r.raise_for_status(); break
                except Exception:
                    import time; time.sleep(min(30,2*(att+1)))
            self.nreq+=1; self.nbytes+=len(r.content)
            if len(self.cache)>4096: self.cache.clear()
            self.cache[b]=r.content
        return self.cache[b]
    def readinto(self, buf):
        n=len(buf); end=min(self.size, self.pos+n)
        if end<=self.pos: return 0
        out=bytearray()
        p=self.pos
        while p<end:
            b=p//self.block; d=self._blk(b); o=p-b*self.block; take=min(end-p, len(d)-o); out+=d[o:o+take]; p+=take
        buf[:len(out)]=out; self.pos=end; return len(out)
