import matplotlib
try:
    import PyQt5  # type: ignore
    matplotlib.use("QtAgg")
except Exception:
    try:
        import PySide2  # type: ignore
        matplotlib.use("QtAgg")
    except Exception:
        matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import time

print('backend:', matplotlib.get_backend())
print('interactive before:', plt.isinteractive())
plt.figure()
plt.plot([0,1,2],[0,1,0])
print('about to call show()')
plt.show()
print('after show()')
# sleep to detect control remaining
for i in range(5):
    print('sleep', i)
    time.sleep(1)
print('done')
