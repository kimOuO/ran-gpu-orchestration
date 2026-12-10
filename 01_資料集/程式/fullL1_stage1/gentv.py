# P232：用 aerial_mcore 產生指定 TC 的測試向量。用法：gentv.py pusch|pdsch TC [TC ...]
import sys, time
import aerial_mcore as NRSimulator
import matlab
ch = sys.argv[1]; tcs = [int(x) for x in sys.argv[2:]]
eng = NRSimulator.initialize()
t = time.time()
fn = {'pusch': eng.testCompGenTV_pusch, 'pdsch': eng.testCompGenTV_pdsch}[ch]
out = fn(matlab.double(tcs), 'genTV', nargout=4)
print(ch, tcs, 'nComp,errCnt,nTV,detErr =', out, 'elapsed %.1f s' % (time.time()-t))
