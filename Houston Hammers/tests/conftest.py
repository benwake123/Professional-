import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from hh import db
from hh.config import Settings
from hh.models import Base


@pytest.fixture
def engine():
    e = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(e)
    db.configure(engine=e)
    return e


@pytest.fixture
def session(engine):
    s = sessionmaker(engine, expire_on_commit=False)()
    yield s
    s.close()


@pytest.fixture
def blank_settings():
    return Settings(_env_file=None)
