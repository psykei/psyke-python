FROM python:3.12-slim-bookworm
ARG PSYKE_VERSION
EXPOSE 8888
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless && apt-get clean
RUN python -m pip install --no-cache-dir jupyter "psyke==$PSYKE_VERSION"
WORKDIR /notebook
COPY test/resources/datasets/*.csv /notebook/datasets/
CMD ["jupyter", "notebook", "--allow-root", "--no-browser", "--ip=0.0.0.0"]
