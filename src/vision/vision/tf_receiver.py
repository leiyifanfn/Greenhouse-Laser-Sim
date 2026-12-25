"""Keep TF ingestion independent of the adjudicator's lifecycle callbacks."""

from threading import Thread

from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_ros import TransformListener

class DedicatedTfReceiver:
    def __init__(self, buffer, owner):
        self.node = Node(owner.get_name() + '_tf_receiver',
                         namespace=owner.get_namespace(), context=owner.context,
                         use_global_arguments=False, enable_rosout=False,
                         start_parameter_services=False,
                         parameter_overrides=[Parameter('use_sim_time', value=
                             owner.get_parameter('use_sim_time').value)])
        self.listener = TransformListener(buffer, self.node)
        self.executor = SingleThreadedExecutor(context=owner.context)
        self.executor.add_node(self.node)
        self.closed = False
        self.thread = Thread(target=self._spin, name='mesh-tf-receiver')
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass

    def close(self):
        if self.closed:
            return
        self.executor.shutdown()
        self.thread.join()
        self.executor.remove_node(self.node)
        self.listener.unregister()
        self.listener = None
        self.node.destroy_node()
        self.closed = True
