"""Wait two seconds after local server startup, before connecting to Minecraft.

Some MineRL builds announce readiness before the server thread binds its port.
Apply the delay in the launcher and in CLI multiprocessing workers only.
"""
import runpy
import sys
import time


def delay_connection():
    from minerl.env.malmo import MinecraftInstance
    connect = MinecraftInstance.create_multiagent_instance_socket

    def wait_for_server(self, socktime):
        time.sleep(2)
        return connect(self, socktime)

    MinecraftInstance.create_multiagent_instance_socket = wait_for_server


if __name__ in ('__main__', '__mp_main__'):
    delay_connection()

if __name__ == '__main__':
    sys.argv.pop(0)
    if sys.argv[0] == 'scripts/mcrl.py':
        from scripts.mcrl import main
        main()
    else:
        runpy.run_path(sys.argv[0], run_name='__main__')
