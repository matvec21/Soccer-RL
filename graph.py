import matplotlib.pyplot as plt

class Graph:
    def __init__(self, titles, size):
        colors = ['r', 'g', 'b', 'purple', 'black', 'orange']
        self.size = len(titles)

        plt.ion()
        self.fig, self.ax = plt.subplots(*size)
        self.ax = [a for i in self.ax for a in i]

        self.data = [[] for i in range(self.size)]
        self.lines = [self.ax[i].plot([], [], colors[i])[0] for i in range(self.size)]

        for i in range(self.size):
            self.ax[i].set_title(titles[i])

    def update(self):
        for i in range(self.size):
            self.lines[i].set_data(range(len(self.data[i])), self.data[i])
            self.ax[i].relim()
            self.ax[i].autoscale_view()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
