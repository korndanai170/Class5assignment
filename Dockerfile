FROM python:3.13

# Location of source code
ENV PROJECT_ROOT /opt/project
RUN mkdir -p $PROJECT_ROOT
WORKDIR $PROJECT_ROOT

# Copying dependencies
COPY ./requirements.txt .

RUN pip install setuptools wheel
RUN pip install -r requirements.txt

#WORKDIR /root
#COPY . .
COPY ./src ./src
COPY ./config ./config
COPY ./example ./example
COPY ./output ./output
COPY ./notebook ./notebook
COPY ./data ./data

RUN pip install --upgrade pip
RUN apt-get update -y && \
    apt-get install -y vim curl && \
    rm -rf /var/lib/apt/lists/*

EXPOSE 8888

# Run Jupyter Lab when container starts
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
