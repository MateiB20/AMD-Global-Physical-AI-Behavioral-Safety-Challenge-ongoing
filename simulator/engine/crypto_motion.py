"""Private reproducible motion draws; independent of observable placement RNG."""
import hashlib,hmac
class MotionRNG:
 def __init__(self,key,counter=0):self.key=bytes.fromhex(key) if isinstance(key,str) else bytes(key);self.counter=int(counter);self.bit_generator=self
 @property
 def state(self):return dict(bit_generator='HMAC_SHA256',key=self.key.hex(),counter=self.counter)
 def random(self):
  block=hmac.new(self.key,self.counter.to_bytes(16,'big'),hashlib.sha256).digest();self.counter+=1
  return (int.from_bytes(block[:8],'big')>>11)/(1<<53)
 def uniform(self,lo=0.,hi=1.):return float(lo)+(float(hi)-float(lo))*self.random()
